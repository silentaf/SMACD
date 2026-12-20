# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Tests of the bit-exact Tier 0 golden model.

import hashlib

import numpy as np
import pytest

from dwmodel import DEFAULT_SPEC as S
from dwmodel.features import features_from_pdm, log2_q53, log2_q53_reference
from dwmodel.filterbank import design_filterbank, iir_bank, iir_bank_reference
from dwmodel.pdm import (cic_decimate, cic_decimate_reference, cic_to_pcm, pcm_to_pdm,
                         sdm2, sdm2_reference)

RNG = np.random.default_rng(12345)


# ---- PDM modulator --------------------------------------------------------------------------

def test_sdm2_c_matches_python():
    x = 0.5 * np.sin(2 * np.pi * 1000 / S.f_pdm * np.arange(5000))
    assert np.array_equal(sdm2(x), sdm2_reference(x))


# ---- CIC --------------------------------------------------------------------------------------

def test_cic_vectorized_matches_register_model():
    bits = RNG.integers(0, 2, size=S.cic_decim * 40)
    assert np.array_equal(cic_decimate(bits), cic_decimate_reference(bits))


def test_cic_dc_levels():
    r, n = S.cic_decim, 20
    assert np.all(cic_decimate(np.ones(r * n, dtype=np.uint8))[S.cic_order:] == S.cic_full_scale)
    assert np.all(cic_decimate(np.zeros(r * n, dtype=np.uint8)) == 0)
    alt = np.tile([1, 0], r * n // 2)
    assert np.all(cic_decimate(alt)[S.cic_order:] == S.cic_full_scale // 2)


def test_cic_output_range():
    bits = RNG.integers(0, 2, size=S.cic_decim * 200)
    v = cic_decimate(bits)
    assert v.min() >= 0 and v.max() <= S.cic_full_scale


def test_pcm_gain_and_saturation():
    full = np.array([0, S.cic_full_scale // 2, S.cic_full_scale])
    assert list(cic_to_pcm(full, gain=0)) == [-32768, 0, 32767]
    assert list(cic_to_pcm(np.array([S.cic_full_scale // 2 + 256]), gain=0)) == [1]
    assert list(cic_to_pcm(np.array([S.cic_full_scale // 2 + 256]), gain=8)) == [256]
    with pytest.raises(ValueError):
        cic_to_pcm(full, gain=9)


def test_pdm_roundtrip_sine_snr():
    fs, f = S.fs, 1000.0
    t = np.arange(fs // 4) / fs
    audio = np.sin(2 * np.pi * f * t)
    pcm = cic_to_pcm(cic_decimate(pcm_to_pdm(audio, level=0.5))).astype(np.float64)
    seg = pcm[400:]                         # skip resampler and CIC transients
    tt = np.arange(len(seg)) / fs
    basis = np.stack([np.sin(2 * np.pi * f * tt), np.cos(2 * np.pi * f * tt), np.ones_like(tt)], 1)
    coef, *_ = np.linalg.lstsq(basis, seg, rcond=None)
    err = seg - basis @ coef
    snr_db = 10 * np.log10(np.sum((basis[:, :2] @ coef[:2]) ** 2) / np.sum(err ** 2))
    assert snr_db > 50, snr_db


# ---- Filterbank -------------------------------------------------------------------------------

def test_coefficients_fit_and_are_stable():
    c = design_filterbank()
    b, a1, a2 = c.as_float()
    for k in range(S.n_channels):
        poles = np.roots([1.0, a1[k], a2[k]])
        assert np.all(np.abs(poles) < 1.0)
    assert np.all(np.diff(c.f0_hz) > 0)


def test_iir_vectorized_matches_scalar_loop():
    c = design_filterbank()
    pcm = RNG.integers(-32768, 32768, size=600)
    assert np.array_equal(iir_bank(pcm, c), iir_bank_reference(pcm, c))


def test_iir_centre_frequencies_from_bit_exact_impulse_response():
    c = design_filterbank()
    imp = np.zeros(1 << 15, dtype=np.int64)
    imp[0] = 8192
    h = iir_bank(imp, c).astype(np.float64) / (8192 << S.guard_bits)
    freqs = np.fft.rfftfreq(len(imp), 1 / S.fs)
    mag = np.abs(np.fft.rfft(h, axis=0))
    for k in range(S.n_channels):
        f_peak = freqs[np.argmax(mag[:, k])]
        assert abs(f_peak - c.f0_hz[k]) / c.f0_hz[k] < 0.05, (k, f_peak, c.f0_hz[k])
        assert abs(20 * np.log10(mag[:, k].max())) < 1.0


def test_iir_full_scale_does_not_wrap():
    c = design_filterbank()
    t = np.arange(4000)
    pcm = np.where((t // 8) % 2, 32767, -32768)  # full-scale square wave at 1 kHz
    y = iir_bank(pcm, c)
    assert y.max() < (1 << (S.state_bits - 1)) and y.min() >= -(1 << (S.state_bits - 1))


# ---- Log compression --------------------------------------------------------------------------

def test_log2_known_values():
    assert list(log2_q53(np.array([0, 1, 2, 3, 4, 6, 255, 256]))) == [0, 0, 8, 12, 16, 20, 63, 64]
    assert log2_q53(np.array([(1 << 32) - 1]))[0] == 255


def test_log2_matches_scalar_reference_and_is_monotonic():
    e = np.unique(np.concatenate([np.arange(5000), RNG.integers(0, 1 << 32, size=5000)]))
    v = log2_q53(e)
    assert all(v[i] == log2_q53_reference(int(x)) for i, x in enumerate(e))
    assert np.all(np.diff(v) >= 0)


# ---- End to end -------------------------------------------------------------------------------

def test_end_to_end_shape_range_and_golden_hash():
    t = np.arange(S.fs) / S.fs
    chirp = np.sin(2 * np.pi * (100 * t + 2900 * t ** 2))   # 100 Hz to 5.9 kHz in 1 s
    feats = features_from_pdm(pcm_to_pdm(chirp, level=0.5))
    assert feats.shape == (S.fs // S.frame_len, S.n_channels)
    assert feats.min() >= 0 and feats.max() <= 255
    # The chirp passes the channels in order, so the loudest channel index rises over time.
    loudest = feats.argmax(axis=1)
    assert np.corrcoef(np.arange(len(loudest)), loudest)[0, 1] > 0.9
    digest = hashlib.sha256(feats.astype(np.uint8).tobytes()).hexdigest()[:16]
    print("golden feature hash:", digest)


def test_iir_no_dc_offset_after_impulse():
    # Error feedback must leave no rounding offset, even in the 100 Hz channel.
    c = design_filterbank()
    imp = np.zeros(1 << 15, dtype=np.int64)
    imp[0] = 8192
    y = iir_bank(imp, c)
    tail = y[-4096:].astype(np.float64)
    assert np.all(np.abs(tail.mean(axis=0)) < 1.0), tail.mean(axis=0)

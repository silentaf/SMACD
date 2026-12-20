# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Coefficient design and the bit-exact IIR band-pass filterbank.
#
# Bit-exact contract with the RTL (iir_bank):
#   * Shared numerator: u[n] = pcm[n] - pcm[n-2] (pcm history resets to 0),
#     U = u << G with G = guard_bits.
#   * Per channel c (direct form I, state and residual reset to 0):
#       acc = b_c*U - a1_c*y_c[n-1] - a2_c*y_c[n-2] + r_c[n-1]
#       y_c[n] = saturate_W(acc >> F)        (arithmetic shift, floor)
#       r_c[n] = acc & (2**F - 1)            (first-order error feedback)
#     with F = coef_frac_bits, W = state_bits. Feeding the truncated bits
#     back puts a zero at DC in the rounding-noise transfer, so the low
#     channels (noise gain up to about 650 at DC) carry no offset.
#   * Coefficients are signed coef_bits integers in Q2.F, written over SPI.
#   * Band-pass prototype: RBJ cookbook, constant 0 dB peak gain.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .spec import DEFAULT_SPEC, FrontEndSpec


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


@dataclass(frozen=True)
class FilterbankCoefs:
    f0_hz: np.ndarray   # (C,) design centre frequencies
    q: np.ndarray       # (C,) design quality factors
    b: np.ndarray       # (C,) int64, Q2.F numerator gain (b0 = -b2 = b)
    a1: np.ndarray      # (C,) int64, Q2.F
    a2: np.ndarray      # (C,) int64, Q2.F

    def as_float(self, spec: FrontEndSpec = DEFAULT_SPEC):
        s = float(1 << spec.coef_frac_bits)
        return self.b / s, self.a1 / s, self.a2 / s


def design_centres(spec: FrontEndSpec = DEFAULT_SPEC):
    """Mel-spaced centre frequencies and Q from the spacing of the neighbours."""
    mels = np.linspace(hz_to_mel(spec.f_min_hz), hz_to_mel(spec.f_max_hz), spec.n_channels)
    f0 = mel_to_hz(mels)
    step = mels[1] - mels[0]
    lo = mel_to_hz(mels - step)
    hi = mel_to_hz(mels + step)
    bw = (hi - lo) / 2.0
    q = np.clip(f0 / bw, spec.q_min, spec.q_max)
    return f0, q


def quantize_coef(x, spec: FrontEndSpec = DEFAULT_SPEC) -> np.ndarray:
    lo, hi = -(1 << (spec.coef_bits - 1)), (1 << (spec.coef_bits - 1)) - 1
    q = np.rint(np.asarray(x, dtype=np.float64) * (1 << spec.coef_frac_bits)).astype(np.int64)
    if np.any(q < lo) or np.any(q > hi):
        raise ValueError("coefficient out of the Q2.F range")
    return q


def design_filterbank(spec: FrontEndSpec = DEFAULT_SPEC, f0=None, q=None) -> FilterbankCoefs:
    """RBJ constant-peak-gain band-pass biquads, normalised by a0 and quantized to Q2.F."""
    if f0 is None or q is None:
        f0_d, q_d = design_centres(spec)
        f0 = f0_d if f0 is None else np.asarray(f0, dtype=np.float64)
        q = q_d if q is None else np.asarray(q, dtype=np.float64)
    w0 = 2.0 * np.pi * np.asarray(f0) / spec.fs
    alpha = np.sin(w0) / (2.0 * np.asarray(q))
    a0 = 1.0 + alpha
    b = alpha / a0
    a1 = -2.0 * np.cos(w0) / a0
    a2 = (1.0 - alpha) / a0
    return FilterbankCoefs(
        f0_hz=np.asarray(f0, dtype=np.float64),
        q=np.asarray(q, dtype=np.float64),
        b=quantize_coef(b, spec),
        a1=quantize_coef(a1, spec),
        a2=quantize_coef(a2, spec),
    )


def iir_bank(pcm: np.ndarray, coefs: FilterbankCoefs, spec: FrontEndSpec = DEFAULT_SPEC) -> np.ndarray:
    """Bit-exact filterbank. pcm: (B, T) or (T,) integer PCM. Returns y: (B, T, C) int64."""
    x = np.asarray(pcm, dtype=np.int64)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[None, :]
    bsz, t_len = x.shape
    f = spec.coef_frac_bits
    fmask = (1 << f) - 1
    lo, hi = -(1 << (spec.state_bits - 1)), (1 << (spec.state_bits - 1)) - 1

    xp = np.concatenate([np.zeros((bsz, 2), dtype=np.int64), x], axis=1)
    u = (xp[:, 2:] - xp[:, :-2]) << spec.guard_bits          # (B, T)

    b = coefs.b[None, :]
    a1 = coefs.a1[None, :]
    a2 = coefs.a2[None, :]
    c = coefs.b.shape[0]
    y1 = np.zeros((bsz, c), dtype=np.int64)
    y2 = np.zeros((bsz, c), dtype=np.int64)
    res = np.zeros((bsz, c), dtype=np.int64)
    out = np.empty((bsz, t_len, c), dtype=np.int64)
    for n in range(t_len):
        acc = b * u[:, n : n + 1] - a1 * y1 - a2 * y2 + res
        res = acc & fmask
        y = np.clip(acc >> f, lo, hi)
        out[:, n, :] = y
        y2 = y1
        y1 = y
    return out[0] if squeeze else out


def iir_bank_reference(pcm, coefs: FilterbankCoefs, spec: FrontEndSpec = DEFAULT_SPEC) -> np.ndarray:
    """Scalar loop version of iir_bank (one channel at a time, the way the RTL schedules it)."""
    f = spec.coef_frac_bits
    lo, hi = -(1 << (spec.state_bits - 1)), (1 << (spec.state_bits - 1)) - 1
    pcm = [int(v) for v in pcm]
    c = len(coefs.b)
    y1 = [0] * c
    y2 = [0] * c
    res = [0] * c
    xm1 = xm2 = 0
    out = np.empty((len(pcm), c), dtype=np.int64)
    for n, xn in enumerate(pcm):
        u = (xn - xm2) << spec.guard_bits
        for ch in range(c):
            acc = int(coefs.b[ch]) * u - int(coefs.a1[ch]) * y1[ch] - int(coefs.a2[ch]) * y2[ch] + res[ch]
            res[ch] = acc & ((1 << f) - 1)
            y = min(max(acc >> f, lo), hi)
            y2[ch] = y1[ch]
            y1[ch] = y
            out[n, ch] = y
        xm2, xm1 = xm1, xn
    return out

# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Frame energy, log compression and the complete Tier 0 front end.
#
# Bit-exact contract with the RTL (feat_frame):
#   * e_c = sum of |y_c[n]| over frame_len consecutive samples (unsigned,
#     energy_bits wide, cannot overflow by construction). Frame k covers
#     samples k*L .. k*L + L - 1, counted from reset. Partial frames are dropped.
#   * Log feature, Q5.3 in 8 bits:
#       e == 0  -> 0
#       else p = index of the leading one (0..31),
#            m = bits p-1 .. p-3 of e (zeros below bit 0), L = 8*p + m.

from __future__ import annotations

import numpy as np

from .filterbank import FilterbankCoefs, design_filterbank, iir_bank
from .pdm import cic_to_pcm, cic_decimate
from .spec import DEFAULT_SPEC, FrontEndSpec


def frame_energy(y: np.ndarray, spec: FrontEndSpec = DEFAULT_SPEC) -> np.ndarray:
    """y: (..., T, C) filter outputs. Returns (..., T // L, C) unsigned energies."""
    y = np.asarray(y, dtype=np.int64)
    n_frames = y.shape[-2] // spec.frame_len
    y = y[..., : n_frames * spec.frame_len, :]
    shape = y.shape[:-2] + (n_frames, spec.frame_len, y.shape[-1])
    return np.abs(y).reshape(shape).sum(axis=-2)


def log2_q53(e: np.ndarray, spec: FrontEndSpec = DEFAULT_SPEC) -> np.ndarray:
    """Leading-one log2 with 3 mantissa bits (Q5.3)."""
    e = np.asarray(e, dtype=np.int64)
    if np.any(e < 0) or np.any(e >= (1 << spec.energy_bits)):
        raise ValueError("energy out of range")
    fb = spec.log_frac_bits
    p = np.where(e > 0, np.frexp(e.astype(np.float64))[1] - 1, 0).astype(np.int64)
    m = ((e << (spec.energy_bits - 1 - p)) >> (spec.energy_bits - 1 - fb)) & ((1 << fb) - 1)
    return np.where(e > 0, (p << fb) + m, 0).astype(np.int64)


def log2_q53_reference(e: int, spec: FrontEndSpec = DEFAULT_SPEC) -> int:
    """Scalar version of log2_q53 written the way the RTL computes it."""
    if e == 0:
        return 0
    p = e.bit_length() - 1
    fb = spec.log_frac_bits
    m = 0
    for i in range(1, fb + 1):
        bit = (e >> (p - i)) & 1 if p - i >= 0 else 0
        m = (m << 1) | bit
    return (p << fb) | m


def features_from_pcm(pcm: np.ndarray, coefs: FilterbankCoefs | None = None,
                      spec: FrontEndSpec = DEFAULT_SPEC) -> np.ndarray:
    """PCM (B, T) or (T,) at fs -> log features (B, frames, C) as int64 in 0..255."""
    if coefs is None:
        coefs = design_filterbank(spec)
    y = iir_bank(pcm, coefs, spec)
    return log2_q53(frame_energy(y, spec), spec)


def features_from_pdm(bits: np.ndarray, gain: int = 0, coefs: FilterbankCoefs | None = None,
                      spec: FrontEndSpec = DEFAULT_SPEC) -> np.ndarray:
    """PDM bits (B, T*R) or (T*R,) -> log features. This is the whole Tier 0 chip."""
    pcm = cic_to_pcm(cic_decimate(bits, spec), gain, spec)
    return features_from_pcm(pcm, coefs, spec)

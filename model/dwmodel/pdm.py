# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: PDM stimulus generation and the bit-exact CIC decimator.
#
# Bit-exact contract with the RTL (cic_decim):
#   * PDM bits enter as unsigned 0/1.
#   * N integrators run at f_pdm, N combs at f_pdm/R, all modulo 2**W with
#     W = 1 + N*log2(R) (25 bits for N=4, R=64). Every register resets to 0.
#   * Output k is taken after input sample (k+1)*R - 1 has been integrated.
#   * PCM conversion: s = cic - 2**(W-2) (needs W+1 bits signed),
#     pcm = saturate_16(s >> (8 - gain)), arithmetic shift, gain in 0..8.

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .spec import DEFAULT_SPEC, FrontEndSpec

_HERE = Path(__file__).resolve().parent
_LIB_PATH = _HERE.parent / "build" / "libsdm2.so"
_lib = None


def _load_lib():
    """Compile the C modulator on first use (gcc -O2), then load it with ctypes."""
    global _lib
    if _lib is not None:
        return _lib
    src = _HERE / "csrc" / "sdm2.c"
    if not _LIB_PATH.exists() or _LIB_PATH.stat().st_mtime < src.stat().st_mtime:
        _LIB_PATH.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", str(_LIB_PATH), str(src)], check=True)
    lib = ctypes.CDLL(str(_LIB_PATH))
    lib.sdm2.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
        ctypes.c_size_t,
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    ]
    lib.sdm2.restype = None
    _lib = lib
    return lib


def sdm2(x: np.ndarray) -> np.ndarray:
    """Second-order sigma-delta modulation of x (values in [-1, 1], at the PDM rate)."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    bits = np.empty(x.shape[-1], dtype=np.uint8)
    state = np.zeros(2, dtype=np.float64)
    _load_lib().sdm2(x, bits, x.shape[-1], state)
    return bits


def sdm2_reference(x: np.ndarray) -> np.ndarray:
    """Pure-Python version of sdm2, for testing the C library on short inputs."""
    v1 = v2 = 0.0
    bits = np.empty(len(x), dtype=np.uint8)
    for k, xk in enumerate(np.asarray(x, dtype=np.float64)):
        y = 1.0 if v2 >= 0.0 else -1.0
        bits[k] = 1 if y > 0 else 0
        v1 += xk - y
        v2 += v1 - y
    return bits


def pcm_to_pdm(audio: np.ndarray, level: float = 0.5, spec: FrontEndSpec = DEFAULT_SPEC) -> np.ndarray:
    """Audio at fs (float, full scale 1.0) to a PDM bit stream at f_pdm.

    The audio is upsampled by R with a polyphase FIR and scaled by `level`
    to stay inside the stable input range of the modulator.
    """
    up = resample_poly(np.asarray(audio, dtype=np.float64), spec.cic_decim, 1)
    return sdm2(np.clip(up * level, -0.7, 0.7))


def cic_decimate(bits: np.ndarray, spec: FrontEndSpec = DEFAULT_SPEC) -> np.ndarray:
    """Bit-exact CIC decimator. bits: (..., T*R) of 0/1. Returns unsigned W-bit values (..., T)."""
    w = spec.cic_width
    mask = (1 << w) - 1
    r = spec.cic_decim
    v = np.asarray(bits, dtype=np.int64)
    n_out = v.shape[-1] // r
    v = v[..., : n_out * r]
    for _ in range(spec.cic_order):
        v = np.cumsum(v, axis=-1, dtype=np.int64) & mask
    v = v[..., r - 1 :: r]
    for _ in range(spec.cic_order):
        prev = np.concatenate([np.zeros_like(v[..., :1]), v[..., :-1]], axis=-1)
        v = (v - prev) & mask
    return v


def cic_decimate_reference(bits: np.ndarray, spec: FrontEndSpec = DEFAULT_SPEC) -> np.ndarray:
    """Register-level loop model of the CIC, the way the RTL computes it (slow, for tests)."""
    w = spec.cic_width
    mask = (1 << w) - 1
    n, r = spec.cic_order, spec.cic_decim
    integ = [0] * n
    comb = [0] * n
    out = []
    for k, b in enumerate(np.asarray(bits, dtype=np.int64)):
        acc = int(b)
        for i in range(n):
            integ[i] = (integ[i] + acc) & mask
            acc = integ[i]
        if k % r == r - 1:
            x = integ[-1]
            for i in range(n):
                y = (x - comb[i]) & mask
                comb[i] = x
                x = y
            out.append(x)
    return np.array(out, dtype=np.int64)


def cic_to_pcm(cic: np.ndarray, gain: int = 0, spec: FrontEndSpec = DEFAULT_SPEC) -> np.ndarray:
    """Remove the 0/1 offset, apply the programmable gain shift and saturate to 16 bits."""
    if not 0 <= gain <= spec.pcm_gain_max:
        raise ValueError(f"gain must be in 0..{spec.pcm_gain_max}")
    s = np.asarray(cic, dtype=np.int64) - (1 << (spec.cic_width - 2))
    lo, hi = -(1 << (spec.pcm_bits - 1)), (1 << (spec.pcm_bits - 1)) - 1
    return np.clip(s >> (spec.pcm_gain_max - gain), lo, hi).astype(np.int64)


def pdm_to_pcm(bits: np.ndarray, gain: int = 0, spec: FrontEndSpec = DEFAULT_SPEC) -> np.ndarray:
    return cic_to_pcm(cic_decimate(bits, spec), gain, spec)

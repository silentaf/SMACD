# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: SRAM image of the delta-GRU weights (memory plan in doc/deltawake_architecture.md).
#
# One 32-bit word holds 4 int8 values, byte k (bits 8k+7:8k) is element 4w+k.
# Weight memory = SRAM A (2048 words) followed by SRAM B (2048 words), word address g:
#   column j of W_ih (input j, j = 0..15):   words 48*j      .. 48*j + 47
#   column k of W_hh (hidden k, k = 0..63):  words 48*(16+k) .. 48*(16+k) + 47
#   one column = 192 values in gate order r, z, n, units 0..63 inside each gate
#   b_ih (192 values) at words 3840..3887, b_hh at words 3888..3935
# SRAM C (256 words): output layer, class c row at words 16*c .. 16*c + 15 (units 0..63),
#   output biases at words 192..194 (classes 0..11).
# SPI word addresses: SRAM A 0x1000 + g, SRAM B 0x1800 + (g - 2048), SRAM C 0x2000 + w.

from __future__ import annotations

import numpy as np

from .gru_int import IntGru

N_IN, HID, N_CLS = 16, 64, 12
COL_WORDS = 3 * HID // 4            # 48
BIAS_IH_W = (N_IN + HID) * COL_WORDS  # 3840
BIAS_HH_W = BIAS_IH_W + 3 * HID // 4  # 3888
AB_WORDS, C_WORDS = 4096, 256
FC_BIAS_W = N_CLS * HID // 4        # 192


def _pack(vals) -> np.ndarray:
    b = (np.asarray(vals, dtype=np.int64) & 0xFF).reshape(-1, 4)
    return (b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24)).astype(np.uint32)


def _unpack(words) -> np.ndarray:
    w = np.asarray(words, dtype=np.int64)
    b = np.stack([(w >> (8 * k)) & 0xFF for k in range(4)], axis=1).reshape(-1)
    return np.where(b >= 128, b - 256, b)


def pack_image(m: IntGru) -> tuple[np.ndarray, np.ndarray]:
    """Returns (weight memory A+B as 4096 words, SRAM C as 256 words)."""
    assert m.w_ih.shape == (3 * HID, N_IN) and m.w_hh.shape == (3 * HID, HID) and m.w_fc.shape == (N_CLS, HID)
    ab = np.zeros(AB_WORDS, dtype=np.uint32)
    for j in range(N_IN):
        ab[COL_WORDS * j : COL_WORDS * (j + 1)] = _pack(m.w_ih[:, j])
    for k in range(HID):
        ab[COL_WORDS * (N_IN + k) : COL_WORDS * (N_IN + k + 1)] = _pack(m.w_hh[:, k])
    ab[BIAS_IH_W : BIAS_IH_W + 48] = _pack(m.b_ih)
    ab[BIAS_HH_W : BIAS_HH_W + 48] = _pack(m.b_hh)
    c = np.zeros(C_WORDS, dtype=np.uint32)
    c[:FC_BIAS_W] = _pack(m.w_fc.reshape(-1))
    c[FC_BIAS_W : FC_BIAS_W + 3] = _pack(m.b_fc)
    return ab, c


def unpack_image(ab: np.ndarray, c: np.ndarray, offset: np.ndarray, tx: int, th: int) -> IntGru:
    w_ih = np.stack([_unpack(ab[COL_WORDS * j : COL_WORDS * (j + 1)]) for j in range(N_IN)], axis=1)
    w_hh = np.stack([_unpack(ab[COL_WORDS * (N_IN + k) : COL_WORDS * (N_IN + k + 1)]) for k in range(HID)], axis=1)
    return IntGru(w_ih, w_hh, _unpack(ab[BIAS_IH_W : BIAS_IH_W + 48]), _unpack(ab[BIAS_HH_W : BIAS_HH_W + 48]),
                  _unpack(c[:FC_BIAS_W]).reshape(N_CLS, HID), _unpack(c[FC_BIAS_W : FC_BIAS_W + 3]),
                  np.asarray(offset, dtype=np.int64), tx, th)


def spi_writes(ab: np.ndarray, c: np.ndarray) -> list[tuple[int, list[int]]]:
    """Burst writes (start address, words) that load the image over SPI."""
    return [(0x1000, ab[:2048].tolist()), (0x1800, ab[2048:].tolist()), (0x2000, c.tolist())]

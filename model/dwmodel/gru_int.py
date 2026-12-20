# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Bit-exact integer delta-GRU (Tier 1 golden model).
#
# Bit-exact contract with the RTL (dgru):
#   Formats (integer value / 2**frac):
#     x  = feature - offset_c, saturated to int8, Q2.5
#     W, b, Wfc, bfc: int8, Q1.6
#     h: int8, Q0.7.  M_r, M_z, M_nx, M_nh: int16, Q5.10
#     r, z: Q0.12 in 0..4096.  n: Q1.10 in -1024..1024
#   Reset (start of an utterance): xr = 0, h = hr = 0,
#     M_r = (b_ir + b_hr) << 4, M_z = (b_iz + b_hz) << 4, M_nx = b_in << 4, M_nh = b_hn << 4.
#   Per frame:
#     dx = x - xr if |x - xr| > TX else 0, xr += dx          (TX = 3)
#     dh = h - hr if |h - hr| > TH else 0, hr += dh          (TH = 12)
#     gx = 4 * W_x dx, gh = W_h dh                             (Q.13, exact)
#     M_r += rnd(gx_r + gh_r, 3), M_z += rnd(gx_z + gh_z, 3)
#     M_nx += rnd(gx_n, 3), M_nh += rnd(gh_n, 3)                (each saturated to int16)
#     r = clamp(M_r + 2048, 0, 4096), z = clamp(M_z + 2048, 0, 4096)     (hard sigmoid, exact)
#     n = clamp(rnd((M_nx << 12) + r * M_nh, 12), -1024, 1024)           (hard tanh)
#     h = sat8(rnd((n << 12) + z * ((h << 3) - n), 15))
#   Decision after the last frame: logits = Wfc h + (bfc << 7), Q.13.
#   rnd(v, k) = (v + 2**(k-1)) >> k with an arithmetic shift (round half up).

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def rnd(v, k):
    return (v + (1 << (k - 1))) >> k


def q(v, frac, bits=8):
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return np.clip(np.rint(np.asarray(v, dtype=np.float64) * (1 << frac)), lo, hi).astype(np.int64)


@dataclass
class IntGru:
    w_ih: np.ndarray    # (3H, I) int8 Q1.6, rows r, z, n
    w_hh: np.ndarray    # (3H, H)
    b_ih: np.ndarray    # (3H,)
    b_hh: np.ndarray    # (3H,)
    w_fc: np.ndarray    # (C, H)
    b_fc: np.ndarray    # (C,)
    offset: np.ndarray  # (I,) feature offsets
    tx: int = 3
    th: int = 12

    @classmethod
    def from_checkpoint(cls, ck: dict, tx: int | None = None, th: int | None = None):
        """From a train_deltagru.py checkpoint. Thresholds default to the trained theta."""
        s = {k: v.detach().cpu().numpy() for k, v in ck["state"].items()}
        theta = float(ck["theta"])
        if ck["shift"] != 5:
            raise ValueError("the integer model assumes a feature shift of 5 (Q2.5 inputs)")
        return cls(q(s["w_ih"], 6), q(s["w_hh"], 6), q(s["b_ih"], 6), q(s["b_hh"], 6),
                   q(s["fc.weight"], 6), q(s["fc.bias"], 6), np.asarray(ck["offset"], dtype=np.int64),
                   tx=int(np.floor(theta * 32)) if tx is None else tx,
                   th=int(np.floor(theta * 128)) if th is None else th)

    @property
    def hidden(self):
        return self.w_hh.shape[1]

    def run(self, feats: np.ndarray, return_stats: bool = False):
        """feats: (B, T, I) uint8 chip features. Returns int logits (B, C), Q.13."""
        f = np.asarray(feats, dtype=np.int64)
        b, t_len, n_in = f.shape
        hd = self.hidden
        x_all = np.clip(f - self.offset, -128, 127)
        xr = np.zeros((b, n_in), dtype=np.int64)
        h = np.zeros((b, hd), dtype=np.int64)
        hr = np.zeros_like(h)
        bias = (self.b_ih + self.b_hh) << 4
        m_rz = np.broadcast_to(bias[: 2 * hd], (b, 2 * hd)).copy()
        m_nx = np.broadcast_to(self.b_ih[2 * hd :] << 4, (b, hd)).copy()
        m_nh = np.broadcast_to(self.b_hh[2 * hd :] << 4, (b, hd)).copy()
        nz_x = nz_h = 0
        for t in range(t_len):
            dx = x_all[:, t] - xr
            dx = np.where(np.abs(dx) > self.tx, dx, 0)
            xr = xr + dx
            dh = h - hr
            dh = np.where(np.abs(dh) > self.th, dh, 0)
            hr = hr + dh
            nz_x += np.count_nonzero(dx)
            nz_h += np.count_nonzero(dh)
            gx = 4 * (dx @ self.w_ih.T)                                      # (B, 3H), Q.13
            gh = dh @ self.w_hh.T                                            # (B, 3H), Q.13
            m_rz = np.clip(m_rz + rnd(gx[:, : 2 * hd] + gh[:, : 2 * hd], 3), -32768, 32767)
            m_nx = np.clip(m_nx + rnd(gx[:, 2 * hd :], 3), -32768, 32767)
            m_nh = np.clip(m_nh + rnd(gh[:, 2 * hd :], 3), -32768, 32767)
            r = np.clip(m_rz[:, :hd] + 2048, 0, 4096)
            z = np.clip(m_rz[:, hd:] + 2048, 0, 4096)
            n = np.clip(rnd((m_nx << 12) + r * m_nh, 12), -1024, 1024)
            h = np.clip(rnd((n << 12) + z * ((h << 3) - n), 15), -128, 127)
        logits = h @ self.w_fc.T + (self.b_fc << 7)
        if return_stats:
            return logits, {"density_x": nz_x / (b * t_len * n_in), "density_h": nz_h / (b * t_len * hd)}
        return logits

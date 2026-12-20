# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Delta-GRU for training (TASKS T07), after Gao et al. (DeltaRNN, FPGA 2018).
#
# With thresholds theta_x = theta_h = 0, hard activations off and quantization
# off, this is exactly torch.nn.GRU, so it can start from the floating-point
# baseline. Per frame t:
#   dx_t = x_t - xr  where |x_t - xr| > theta_x, else 0   (xr: last value sent)
#   dh   = h_{t-1} - hr where |h_{t-1} - hr| > theta_h, else 0
#   M_r  += W_xr dx + W_hr dh      M_z  += W_xz dx + W_hz dh
#   M_nx += W_xn dx                M_nh += W_hn dh        (memories start at the biases)
#   r = sig(M_r), z = sig(M_z), n = tanh(M_nx + r * M_nh)
#   h_t = (1 - z) * n + z * h_{t-1}
# The chip does work only for the non-zero entries of dx and dh, so the share
# of zeros is the share of skipped multiply-accumulates and weight reads.

from __future__ import annotations

import torch
from torch import nn


def fake_quant(x: torch.Tensor, bits: int, frac: int) -> torch.Tensor:
    """Round to a signed fixed-point grid (frac fractional bits), saturate, straight-through gradient."""
    s = float(1 << frac)
    lo, hi = -(1 << (bits - 1)) / s, ((1 << (bits - 1)) - 1) / s
    q = torch.clamp(torch.round(x * s) / s, lo, hi)
    return x + (q - x).detach()


def hard_sigmoid(x):
    return torch.clamp(0.25 * x + 0.5, 0.0, 1.0)     # slope 1/4: a shift in hardware


def hard_tanh(x):
    return torch.clamp(x, -1.0, 1.0)


class DeltaGru(nn.Module):
    def __init__(self, n_in=16, hidden=64, n_classes=12, theta_x=0.0, theta_h=0.0,
                 hard=False, quant=False, w_bits=8, w_frac=6, x_bits=8, x_frac=5,
                 h_bits=8, h_frac=7, m_bits=16, m_frac=10):
        super().__init__()
        self.n_in, self.hidden = n_in, hidden
        self.w_ih = nn.Parameter(torch.empty(3 * hidden, n_in))     # rows: r, z, n (torch order)
        self.w_hh = nn.Parameter(torch.empty(3 * hidden, hidden))
        self.b_ih = nn.Parameter(torch.zeros(3 * hidden))
        self.b_hh = nn.Parameter(torch.zeros(3 * hidden))
        self.fc = nn.Linear(hidden, n_classes)
        k = hidden ** -0.5
        for p in (self.w_ih, self.w_hh, self.b_ih, self.b_hh):
            nn.init.uniform_(p, -k, k)
        self.theta_x, self.theta_h = theta_x, theta_h
        self.hard, self.quant = hard, quant
        # Formats: weights Q1.6, inputs Q2.5 (lossless for integer features shifted by 5),
        # hidden state Q0.7 (h is in [-1, 1]), pre-activation memories 16-bit Q5.10 accumulators.
        self.w_bits, self.w_frac = w_bits, w_frac
        self.x_bits, self.x_frac = x_bits, x_frac
        self.h_bits, self.h_frac = h_bits, h_frac
        self.m_bits, self.m_frac = m_bits, m_frac

    @classmethod
    def from_gru(cls, gru: nn.GRU, fc: nn.Linear, **kw):
        m = cls(gru.input_size, gru.hidden_size, fc.out_features, **kw)
        with torch.no_grad():
            m.w_ih.copy_(gru.weight_ih_l0)
            m.w_hh.copy_(gru.weight_hh_l0)
            m.b_ih.copy_(gru.bias_ih_l0)
            m.b_hh.copy_(gru.bias_hh_l0)
            m.fc.load_state_dict(fc.state_dict())
        return m

    def _w(self, w):
        return fake_quant(w, self.w_bits, self.w_frac) if self.quant else w

    def _q(self, a, bits, frac):
        return fake_quant(a, bits, frac) if self.quant else a

    def forward(self, x, return_stats=False):
        """x: (B, T, n_in) normalised features. Returns logits (B, classes) after the last frame."""
        b, t_len, _ = x.shape
        hdim = self.hidden
        w_ih, w_hh = self._w(self.w_ih), self._w(self.w_hh)
        b_ih, b_hh = self._w(self.b_ih), self._w(self.b_hh)
        sig = hard_sigmoid if self.hard else torch.sigmoid
        tanh = hard_tanh if self.hard else torch.tanh

        x = self._q(x, self.x_bits, self.x_frac)
        xr = torch.zeros(b, self.n_in, device=x.device)
        h = torch.zeros(b, hdim, device=x.device)
        hr = torch.zeros_like(h)
        m_rz = (b_ih[: 2 * hdim] + b_hh[: 2 * hdim]).expand(b, -1)
        m_nx = b_ih[2 * hdim :].expand(b, -1)
        m_nh = b_hh[2 * hdim :].expand(b, -1)
        nz_x = nz_h = 0.0
        for t in range(t_len):
            dx = x[:, t] - xr
            dh = h - hr
            if self.theta_x > 0:
                fire_x = (dx.abs() > self.theta_x).float()
                dx = dx * fire_x
            if self.theta_h > 0:
                fire_h = (dh.abs() > self.theta_h).float()
                dh = dh * fire_h
            xr = xr + dx
            hr = hr + dh
            nz_x = nz_x + (dx != 0).float().mean()
            nz_h = nz_h + (dh != 0).float().mean()
            gx = dx @ w_ih.t()
            gh = dh @ w_hh.t()
            mq = (self.m_bits, self.m_frac)
            m_rz = self._q(m_rz + gx[:, : 2 * hdim] + gh[:, : 2 * hdim], *mq)
            m_nx = self._q(m_nx + gx[:, 2 * hdim :], *mq)
            m_nh = self._q(m_nh + gh[:, 2 * hdim :], *mq)
            r = sig(m_rz[:, :hdim])
            z = sig(m_rz[:, hdim:])
            n = tanh(m_nx + r * m_nh)
            h = self._q((1 - z) * n + z * h, self.h_bits, self.h_frac)
        logits = self.fc(h) if not self.quant else (
            h @ self._w(self.fc.weight).t() + self._w(self.fc.bias))
        if return_stats:
            return logits, {"density_x": float(nz_x / t_len), "density_h": float(nz_h / t_len)}
        return logits

    def mac_fraction(self, density_x: float, density_h: float) -> float:
        """Share of the dense GRU multiply-accumulates (and weight reads) the delta-GRU still does."""
        dense = 3 * self.hidden * (self.n_in + self.hidden)
        return 3 * self.hidden * (density_x * self.n_in + density_h * self.hidden) / dense

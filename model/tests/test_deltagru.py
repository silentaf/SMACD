# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: The delta-GRU with zero thresholds must equal torch.nn.GRU.

import pytest

torch = pytest.importorskip("torch")

from dwmodel.deltagru import DeltaGru  # noqa: E402


def test_zero_threshold_equals_torch_gru():
    torch.manual_seed(0)
    gru = torch.nn.GRU(16, 64, batch_first=True)
    fc = torch.nn.Linear(64, 12)
    x = torch.randn(5, 62, 16)
    h, _ = gru(x)
    ref = fc(h[:, -1])
    m = DeltaGru.from_gru(gru, fc)
    out, st = m(x, return_stats=True)
    assert torch.allclose(out, ref, atol=1e-5)
    assert st["density_x"] == pytest.approx(1.0) and st["density_h"] > 0.98   # frame 0 has h = 0, so 61 of 62 frames fire


def test_threshold_reduces_work():
    torch.manual_seed(0)
    m = DeltaGru(theta_x=0.3, theta_h=0.3)
    x = torch.cumsum(0.1 * torch.randn(4, 62, 16), dim=1)   # slowly varying input
    _, st = m(x, return_stats=True)
    assert st["density_x"] < 0.6
    assert 0 < m.mac_fraction(st["density_x"], st["density_h"]) < 1

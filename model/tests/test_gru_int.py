# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: The integer delta-GRU must follow the fake-quant training model closely.

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dwmodel.deltagru import DeltaGru  # noqa: E402
from dwmodel.gru_int import IntGru, rnd  # noqa: E402


def test_rnd_is_round_half_up():
    assert [int(rnd(v, 2)) for v in (-6, -5, -2, -1, 1, 2, 5, 6)] == [-1, -1, 0, 0, 0, 1, 1, 2]


def test_int_model_tracks_fake_quant_model():
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    theta = 0.1
    fq = DeltaGru(16, 32, 12, theta_x=theta, theta_h=theta, hard=True, quant=True)
    offset = np.full(16, 130, dtype=np.int64)
    ck = {"state": fq.state_dict(), "theta": theta, "offset": offset, "shift": 5}
    m = IntGru.from_checkpoint(ck)
    assert (m.tx, m.th) == (3, 12)
    walk = np.cumsum(rng.integers(-6, 7, size=(64, 40, 16)), axis=1) + 130
    feats = np.clip(walk, 0, 255).astype(np.uint8)
    li = m.run(feats).astype(np.float64) / 8192.0
    with torch.no_grad():
        lf = fq(torch.tensor((feats.astype(np.float32) - 130.0) / 32.0)).numpy()
    assert np.max(np.abs(li - lf)) < 0.15
    assert np.mean(li.argmax(1) == lf.argmax(1)) > 0.9


def test_silence_does_no_work_after_settling():
    rng = np.random.default_rng(2)
    fq = DeltaGru(16, 32, 12, theta_x=0.1, theta_h=0.1, hard=True, quant=True)
    m = IntGru.from_checkpoint({"state": fq.state_dict(), "theta": 0.1,
                                "offset": np.zeros(16, dtype=np.int64), "shift": 5})
    feats = np.zeros((2, 60, 16), dtype=np.uint8)   # constant input equal to the offset
    _, st = m.run(feats, return_stats=True)
    assert st["density_x"] == 0.0
    assert st["density_h"] < 0.2


def test_weight_image_roundtrip_and_fits():
    from dwmodel.weights_image import pack_image, unpack_image, spi_writes, BIAS_HH_W
    fq = DeltaGru(16, 64, 12, theta_x=0.1, theta_h=0.1, hard=True, quant=True)
    m = IntGru.from_checkpoint({"state": fq.state_dict(), "theta": 0.1,
                                "offset": np.arange(16, dtype=np.int64) + 120, "shift": 5})
    ab, c = pack_image(m)
    assert BIAS_HH_W + 48 <= 4096
    m2 = unpack_image(ab, c, m.offset, m.tx, m.th)
    for name in ("w_ih", "w_hh", "b_ih", "b_hh", "w_fc", "b_fc"):
        assert np.array_equal(getattr(m, name), getattr(m2, name)), name
    feats = np.random.default_rng(0).integers(0, 256, size=(3, 20, 16)).astype(np.uint8)
    assert np.array_equal(m.run(feats), m2.run(feats))
    assert sum(len(w) for _, w in spi_writes(ab, c)) == 4096 + 256

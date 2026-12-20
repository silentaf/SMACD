# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Export the integer delta-GRU and a few test-set clips for the Tier 1 RTL testbenches.
# The output holds no expected values: the testbench runs dwmodel.gru_int itself (numpy only, no
# PyTorch in the tool container), so the vectors cannot go stale against the model.
#
# Usage: python scripts/gen_gru_vectors.py --features <npz> --ckpt runs/deltagru_v2/theta_0.1.pt \
#            --out ../macros/dw_gru/testbenches/vectors/gru_trained.npz [--clips 24]

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dwmodel.gru_int import IntGru, decide  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--clips", type=int, default=24)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    d = np.load(args.features)
    x, y = d[f"x_{args.split}"], d[f"y_{args.split}"]
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    m = IntGru.from_checkpoint(ck)

    # two clips per class where possible, chosen with a fixed seed
    rng = np.random.default_rng(2027)
    idx = []
    for c in np.unique(y):
        pool = np.flatnonzero(y == c)
        idx += rng.choice(pool, size=min(2, len(pool)), replace=False).tolist()
    idx = np.array(idx[: args.clips])

    logits = m.run(x[idx])
    correct = sum(decide(l)[0] == t for l, t in zip(logits, y[idx]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, w_ih=m.w_ih, w_hh=m.w_hh, b_ih=m.b_ih, b_hh=m.b_hh, w_fc=m.w_fc,
                        b_fc=m.b_fc, offset=m.offset, tx=m.tx, th=m.th, features=x[idx].astype(np.uint8),
                        labels=y[idx], test_index=idx, theta=float(ck["theta"]))
    print(f"wrote {args.out}: {len(idx)} clips of {x.shape[1]} frames, {correct} classified correctly, "
          f"tx={m.tx} th={m.th}")


if __name__ == "__main__":
    main()

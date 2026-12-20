# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Accuracy of the bit-exact integer delta-GRU against the trained fake-quant model.
#
# Usage: python scripts/eval_int.py --features <npz> --ckpt runs/deltagru_v2/theta_0.1.pt [--split test]

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dwmodel.deltagru import DeltaGru  # noqa: E402
from dwmodel.gru_int import IntGru  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    d = np.load(args.features)
    x, y = d[f"x_{args.split}"], d[f"y_{args.split}"]
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    m = IntGru.from_checkpoint(ck)
    logits, st = m.run(x, return_stats=True)
    pred_int = logits.argmax(1)
    acc_int = float((pred_int == y).mean())

    fq = DeltaGru(16, m.hidden, len(m.b_fc), theta_x=ck["theta"], theta_h=ck["theta"], hard=True, quant=True)
    fq.load_state_dict(ck["state"])
    fq.eval()
    xf = torch.tensor((x.astype(np.float32) - ck["offset"].astype(np.float32)) / 32.0)
    with torch.no_grad():
        pred_fq = torch.cat([fq(xf[i : i + 1024]).argmax(1) for i in range(0, len(xf), 1024)]).numpy()
    acc_fq = float((pred_fq == y).mean())
    agree = float((pred_fq == pred_int).mean())
    frac = 3 * m.hidden * (st["density_x"] * 16 + st["density_h"] * m.hidden) / (3 * m.hidden * (16 + m.hidden))
    r = {"split": args.split, "theta": ck["theta"], "tx": m.tx, "th": m.th, "acc_int": acc_int,
         "acc_fakequant": acc_fq, "prediction_agreement": agree, **st, "mac_fraction": frac,
         "max_abs_weight_code": int(max(np.abs(m.w_ih).max(), np.abs(m.w_hh).max()))}
    print(json.dumps(r, indent=2))
    (args.ckpt.parent / f"int_eval_{args.split}_{args.ckpt.stem}.json").write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()

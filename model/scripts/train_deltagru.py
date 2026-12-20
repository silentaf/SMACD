# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Fine-tune the delta-GRU from the floating-point baseline over a sweep of
# delta thresholds and report accuracy against the share of skipped work (TASKS T07).
#
# Input normalisation is hardware friendly: x = (feature - offset_c) / 2**k with an
# integer offset per channel and one power-of-two scale, so the chip needs a
# subtraction and a shift.
#
# Usage: python scripts/train_deltagru.py --features <npz> --baseline runs/baseline_h64/model.pt
#            [--thetas 0 0.05 0.1 0.2 0.3] [--epochs 15] [--hard] [--quant]

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dwmodel.deltagru import DeltaGru  # noqa: E402
from train_baseline import KwsGru, augment  # noqa: E402


def evaluate(model, x, y, bs=1024):
    model.eval()
    correct, dx, dh, n = 0, 0.0, 0.0, 0
    with torch.no_grad():
        for i in range(0, len(x), bs):
            logits, st = model(x[i : i + bs], return_stats=True)
            correct += (logits.argmax(1) == y[i : i + bs]).sum().item()
            k = len(logits)
            dx += st["density_x"] * k
            dh += st["density_h"] * k
            n += k
    return correct / n, dx / n, dh / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument("--thetas", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hard", action="store_true", help="hard-sigmoid and hard-tanh")
    ap.add_argument("--quant", action="store_true", help="8-bit weights and activations (fake quant)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("runs/deltagru"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(args.features)
    offset = np.rint(d["x_train"].reshape(-1, d["x_train"].shape[2]).mean(0)).astype(np.int64)
    k = int(round(math.log2(float(d["x_train"].reshape(-1, d["x_train"].shape[2]).std(0).mean()))))
    scale = float(1 << k)

    def prep(name):
        x = ((d[f"x_{name}"].astype(np.float32) - offset.astype(np.float32)) / scale).astype(np.float32)
        return torch.tensor(x, device=dev), torch.tensor(d[f"y_{name}"], device=dev)

    xtr, ytr = prep("train")
    xva, yva = prep("val")
    xte, yte = prep("test")
    print(f"hardware normalisation: offsets {offset.tolist()}, shift {k}")

    ck = torch.load(args.baseline, map_location=dev)
    base = KwsGru(xtr.shape[2], ck["hidden"], int(ytr.max()) + 1).to(dev)
    base.load_state_dict(ck["state"])

    results = []
    args.out.mkdir(parents=True, exist_ok=True)
    for theta in args.thetas:
        model = DeltaGru.from_gru(base.gru, base.fc, theta_x=theta, theta_h=theta,
                                  hard=args.hard, quant=args.quant).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        steps = args.epochs * ((len(xtr) + args.bs - 1) // args.bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
        best, best_state = -1.0, None
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(len(xtr), device=dev)
            for i in range(0, len(xtr), args.bs):
                idx = perm[i : i + args.bs]
                xb = augment(xtr[idx] * scale, rng_gain=8.0) / scale    # gain shift in feature units
                loss = loss_fn(model(xb), ytr[idx])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            acc, _, _ = evaluate(model, xva, yva)
            if acc > best:
                best, best_state = acc, {kk: v.clone() for kk, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        test_acc, dx, dh = evaluate(model, xte, yte)
        frac = model.mac_fraction(dx, dh)
        r = {"theta": theta, "val": best, "test": test_acc, "density_x": dx, "density_h": dh,
             "mac_fraction": frac, "hard": args.hard, "quant": args.quant}
        results.append(r)
        print(f"theta {theta:5.2f}  val {best:.4f}  test {test_acc:.4f}  "
              f"dx {dx:.3f}  dh {dh:.3f}  MACs kept {frac:.3f} ({1 / max(frac, 1e-9):.1f}x fewer)", flush=True)
        torch.save({"state": best_state, "offset": offset, "shift": k, "theta": theta,
                    "hard": args.hard, "quant": args.quant}, args.out / f"theta_{theta:g}.pt")
    tag = ("hard_" if args.hard else "") + ("quant_" if args.quant else "")
    (args.out / f"sweep_{tag or 'float_'}results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

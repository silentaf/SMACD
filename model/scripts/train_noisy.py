# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Noise-robust fine-tuning of the delta-GRU (TASKS T07). Starts from a train_deltagru.py
# checkpoint (hard activations, fake quant) and keeps its feature offsets and shift, so the chip's
# OFFSET registers and trigger level stay valid. Each batch mixes clean aligned clips (with the usual
# gain and time-shift augmentation) and noisy 1.5 s streams from extract_noisy.py, cut to 62-frame
# windows from 6 frames before the absolute energy trigger (level 200, 3 frames, the chip default when
# v3 was trained, the chip now defaults to the noise-floor trigger), jittered by up to 4 frames, or at a random point when the stream never triggers.
# Model selection uses the mean of clean and noisy validation accuracy.
#
# Usage: python scripts/train_noisy.py --clean <dw_features_v0.npz> --noisy <dw_features_noisy_v1.npz>
#          --init runs/deltagru_v2/theta_0.1.pt --out runs/deltagru_v3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dwmodel.deltagru import DeltaGru  # noqa: E402
from train_baseline import augment  # noqa: E402

WIN, LEVEL, NEED, PRE = 62, 200, 3, 6


def window_starts(x: np.ndarray, offset: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Start of the chip's window in each stream, random when the stream never triggers."""
    e = (x.astype(np.int64) - offset).sum(axis=2)
    hit = e > LEVEL
    starts = np.empty(len(x), dtype=np.int64)
    span = x.shape[1] - WIN
    for i in range(len(x)):
        cnt, s = 0, None
        for f in range(x.shape[1]):
            cnt = cnt + 1 if hit[i, f] else 0
            if cnt >= NEED:
                s = f - min(PRE, f)
                break
        starts[i] = int(rng.integers(0, span + 1)) if s is None else min(s, span)
    return starts


def cut(x: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
    idx = starts[:, None] + torch.arange(WIN, device=x.device)[None, :]
    return torch.gather(x, 1, idx[:, :, None].expand(-1, -1, x.shape[2]))


def accuracy(model, x, y, bs=2048):
    model.eval()
    c = 0
    with torch.no_grad():
        for i in range(0, len(x), bs):
            c += (model(x[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item()
    return c / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True, type=Path)
    ap.add_argument("--noisy", required=True, type=Path)
    ap.add_argument("--init", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("runs/deltagru_v3"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.init, map_location=dev, weights_only=False)
    offset, k, theta = np.asarray(ck["offset"], dtype=np.int64), int(ck["shift"]), float(ck["theta"])
    scale = float(1 << k)
    c, n = np.load(args.clean), np.load(args.noisy)

    def t(a):
        return torch.tensor(((a.astype(np.float32) - offset.astype(np.float32)) / scale), device=dev)

    xc, yc = t(c["x_train"]), torch.tensor(c["y_train"], device=dev)
    xcv, ycv = t(c["x_val"]), torch.tensor(c["y_val"], device=dev)
    xn, yn = t(n["x_train"]), torch.tensor(n["y_train"], device=dev)
    sn = torch.tensor(window_starts(n["x_train"], offset, rng), device=dev)
    xnv = cut(t(n["x_val"]), torch.tensor(window_starts(n["x_val"], offset, rng), device=dev))
    ynv = torch.tensor(n["y_val"], device=dev)
    span = xn.shape[1] - WIN

    hidden = ck["state"]["w_hh"].shape[1]
    model = DeltaGru(16, hidden, 12, theta_x=theta, theta_h=theta, hard=ck["hard"], quant=ck["quant"]).to(dev)
    model.load_state_dict(ck["state"])
    v0 = (accuracy(model, xcv, ycv), accuracy(model, xnv, ynv))
    print(f"start: val clean {v0[0]:.4f} noisy {v0[1]:.4f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    half = args.bs // 2
    steps_ep = len(xn) // half
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_ep)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best, best_state, log = -1.0, None, []
    for ep in range(args.epochs):
        model.train()
        pn = torch.randperm(len(xn), device=dev)
        for i in range(steps_ep):
            ib = pn[i * half:(i + 1) * half]
            ic = torch.randint(0, len(xc), (half,), device=dev)
            jit = torch.randint(-4, 5, (half,), device=dev)
            xb_n = cut(xn[ib], (sn[ib] + jit).clamp(0, span))
            xb_c = augment(xc[ic] * scale, rng_gain=8.0) / scale
            xb = torch.cat([xb_c, xb_n])
            yb = torch.cat([yc[ic], yn[ib]])
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        vc, vn = accuracy(model, xcv, ycv), accuracy(model, xnv, ynv)
        log.append({"epoch": ep, "val_clean": vc, "val_noisy": vn})
        print(f"epoch {ep:2d}: val clean {vc:.4f} noisy {vn:.4f}", flush=True)
        if (vc + vn) / 2 > best:
            best, best_state = (vc + vn) / 2, {kk: v.clone() for kk, v in model.state_dict().items()}
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "offset": offset, "shift": k, "theta": theta, "hard": ck["hard"],
                "quant": ck["quant"], "init": str(args.init)}, args.out / f"theta_{theta:g}.pt")
    (args.out / "train_log.json").write_text(json.dumps({"start": v0, "epochs": log}, indent=1))
    print("best mean val", best)


if __name__ == "__main__":
    main()

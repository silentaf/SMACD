# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Floating-point GRU baseline on the bit-exact chip features (TASKS T05).
# It sets the accuracy the quantized delta-GRU (T07) is measured against.
#
# Usage: python scripts/train_baseline.py --features <features.npz> [--epochs 40] [--hidden 64]

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


class KwsGru(nn.Module):
    def __init__(self, n_in=16, hidden=64, n_classes=12):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x):                 # x: (B, T, C), normalised features
        h, _ = self.gru(x)
        return self.fc(h[:, -1])          # decision after the last frame


def augment(x, rng_gain=8.0, max_shift=6):
    """Loudness: a gain change shifts every log feature (Q5.3, 8 units = 6 dB) by the same amount.
    Time: roll by up to max_shift frames (about 100 ms)."""
    b = x.shape[0]
    x = x + (torch.rand(b, 1, 1, device=x.device) * 2 - 1) * rng_gain
    shifts = torch.randint(-max_shift, max_shift + 1, (b,))
    return torch.stack([torch.roll(x[i], int(s), dims=0) for i, s in enumerate(shifts)])


def evaluate(model, x, y, mean, std, bs=1024):
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(x), bs):
            xb = (x[i : i + bs] - mean) / std
            correct += (model(xb).argmax(1) == y[i : i + bs]).sum().item()
    return correct / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("runs/baseline"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(args.features)
    t = lambda k, dt: torch.tensor(d[k], dtype=dt, device=dev)  # noqa: E731
    xtr, ytr = t("x_train", torch.float32), t("y_train", torch.long)
    xva, yva = t("x_val", torch.float32), t("y_val", torch.long)
    xte, yte = t("x_test", torch.float32), t("y_test", torch.long)
    mean = xtr.mean(dim=(0, 1), keepdim=True)
    std = xtr.std(dim=(0, 1), keepdim=True) + 1e-3

    model = KwsGru(xtr.shape[2], args.hidden, int(ytr.max()) + 1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * ((len(xtr) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device {dev}, params {n_params}, train {len(xtr)}, val {len(xva)}, test {len(xte)}")

    best, best_state = 0.0, None
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(xtr), device=dev)
        for i in range(0, len(xtr), args.bs):
            idx = perm[i : i + args.bs]
            xb = (augment(xtr[idx]) - mean) / std
            loss = loss_fn(model(xb), ytr[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        acc = evaluate(model, xva, yva, mean, std)
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
        print(f"epoch {ep + 1:3d} loss {loss.item():.3f} val {acc:.4f} ({time.time() - t0:.1f} s)", flush=True)

    model.load_state_dict(best_state)
    test_acc = evaluate(model, xte, yte, mean, std)
    print(f"best val {best:.4f}, test {test_acc:.4f}")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "mean": mean.cpu(), "std": std.cpu(), "hidden": args.hidden},
               args.out / "model.pt")
    (args.out / "result.json").write_text(json.dumps(
        {"val": best, "test": test_acc, "params": n_params, "hidden": args.hidden, "epochs": args.epochs}, indent=2))


if __name__ == "__main__":
    main()

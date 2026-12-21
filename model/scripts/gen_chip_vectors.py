# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Audio for the chip-level end-to-end test (testbenches/cocotb/deltawake_top_tb.py,
# test_wake_from_audio): a test-split keyword placed 0.4 s into 1.6 s of quiet held-out background
# noise. The clip is chosen so that the bit-exact model (PDM, front end, the dw_gru_top window rules
# with reset values, IntGru) wakes on the right keyword. Stored as 16-bit PCM at 16 kHz.
#
# Usage: python scripts/gen_chip_vectors.py --ckpt runs/deltagru_v3/theta_0.1.pt

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dwmodel.features import features_from_pdm  # noqa: E402
from dwmodel.gru_int import IntGru, decide  # noqa: E402
from dwmodel.gscd import KEYWORDS, SR, build_split, read_wav  # noqa: E402
from dwmodel.noise import mix, noise_files, pick_segment  # noqa: E402
from dwmodel.pdm import pcm_to_pdm  # noqa: E402

LEVEL, TOTAL, AT = 0.5, int(1.6 * SR), int(0.4 * SR)


def window(feats, off, level=200, need=2, pre=6, length=62, rise=4):
    """dw_gru_top reset values: noise-floor trigger."""
    cnt, floor = 0, None
    for f, x in enumerate(feats):
        e = int(np.sum(x.astype(np.int64) - off))
        floor = e + rise if floor is None else (e if e < floor else floor + rise)
        cnt = cnt + 1 if e - floor > level else 0
        if cnt >= need:
            s = f - min(pre, f)
            return (feats[s:s + length], f) if s + length <= len(feats) else (None, f)
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("../../datasets/speech_commands_v0.02"))
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("../testbenches/vectors/wake_stream.npz"))
    ap.add_argument("--word", default="yes")
    args = ap.parse_args()

    m = IntGru.from_checkpoint(torch.load(args.ckpt, map_location="cpu", weights_only=False))
    off = np.asarray(m.offset, dtype=np.int64)
    rng = np.random.default_rng(11)
    files = noise_files(args.data)
    label = KEYWORDS.index(args.word)
    items = [it for it in build_split(args.data)["test"] if it.label == label]
    for it in items[:40]:
        nf, o = pick_segment(rng, files, TOTAL, "test")
        audio = mix(read_wav(Path(it.path)), AT, TOTAL, nf, o, gain=0.003)
        pcm16 = np.round(audio * 32767).astype(np.int16)
        feats = features_from_pdm(pcm_to_pdm(pcm16 / 32768.0, LEVEL))
        win, trig = window(feats, off)
        if win is None:
            continue
        st = m.init_state(1)
        for x in win:
            m.step(st, m.x_from_features(x[None]))
        best, margin = decide(m.logits(st["h"])[0])
        if best == label and margin > 8192:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.out, pcm=pcm16, label=label, clip=Path(it.path).name,
                                noise=Path(nf).name, trigger=trig, best=best, margin=margin)
            print(f"{it.path}: trigger at frame {trig} of {len(feats)}, best {KEYWORDS[best]}, margin {margin}"
                  f" -> {args.out}")
            return
    raise SystemExit("no clip found")


if __name__ == "__main__":
    main()

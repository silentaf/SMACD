# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Run every Speech Commands clip through the bit-exact chip front end
# (audio -> PDM -> CIC -> filterbank -> log features) and save the features.
#
# Usage: python scripts/extract_features.py --data <gscd_dir> --out <features.npz> [--jobs N]

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dwmodel import DEFAULT_SPEC as S  # noqa: E402
from dwmodel.features import features_from_pcm  # noqa: E402
from dwmodel.filterbank import design_filterbank  # noqa: E402
from dwmodel.gscd import CLASSES, build_split, load_audio  # noqa: E402
from dwmodel.pdm import cic_decimate, cic_to_pcm, pcm_to_pdm  # noqa: E402

LEVEL = 0.5   # audio full scale -> 0.5 of the modulator range
GAIN = 0      # programmable PCM gain (shift of 8)


def chunk_features(items):
    coefs = design_filterbank(S)
    pcm = np.stack([cic_to_pcm(cic_decimate(pcm_to_pdm(load_audio(it), LEVEL, S), S), GAIN, S)
                    for it in items])
    return features_from_pcm(pcm, coefs, S).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="clips per split, 0 = all (for quick tests)")
    args = ap.parse_args()

    splits = build_split(args.data)
    out = {}
    for name, items in splits.items():
        if args.limit:
            items = items[: args.limit]
        t0 = time.time()
        chunks = [items[i : i + args.chunk] for i in range(0, len(items), args.chunk)]
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            feats = np.concatenate(list(ex.map(chunk_features, chunks)))
        out[f"x_{name}"] = feats
        out[f"y_{name}"] = np.array([it.label for it in items], dtype=np.int64)
        counts = np.bincount(out[f"y_{name}"], minlength=len(CLASSES))
        print(f"{name}: {feats.shape} in {time.time() - t0:.0f} s, per class {counts.tolist()}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, classes=np.array(CLASSES), level=LEVEL, gain=GAIN, **out)
    print("saved", args.out)


if __name__ == "__main__":
    main()

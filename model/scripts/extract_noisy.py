# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Noisy training streams for the noise-robust delta-GRU (TASKS T07). Each train or
# validation clip is placed at a random point of a 1.5 s stream of background noise (train part of
# the noise files, dwmodel/noise.py) and run through the bit-exact chip front end. A quarter of the
# streams use a quiet noise floor, the rest an SNR between 0 and 25 dB. Silence items are noise
# only, at a gain between 0.001 and 0.3 (log-uniform).
#
# Usage: python scripts/extract_noisy.py --data <gscd_dir> --out <npz> [--copies 2]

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
from dwmodel.gscd import SR, build_split, read_wav  # noqa: E402
from dwmodel.noise import mix  # noqa: E402
from dwmodel.pdm import cic_decimate, cic_to_pcm, pcm_to_pdm  # noqa: E402

LEVEL, GAIN = 0.5, 0          # as in extract_features.py
TOTAL = SR * 3 // 2


def render(job):
    path, at, nf, off, gain, snr = job
    clip = read_wav(Path(path)) if path else None
    return mix(clip, at, TOTAL, nf, off, gain=gain, snr_db=snr)


def chunk(jobs):
    coefs = design_filterbank(S)
    pcm = np.stack([cic_to_pcm(cic_decimate(pcm_to_pdm(render(j), LEVEL, S), S), GAIN, S) for j in jobs])
    return features_from_pcm(pcm, coefs, S).astype(np.uint8)


def main():
    from dwmodel.noise import noise_files, pick_segment

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("../../datasets/speech_commands_v0.02"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--copies", type=int, default=2, help="noisy copies of each train clip")
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()

    rng = np.random.default_rng(7)
    files = noise_files(args.data)
    splits = build_split(args.data)
    out = {}
    for name in ("train", "val"):
        js, ys, ats = [], [], []
        for _ in range(args.copies if name == "train" else 1):
            for it in splits[name]:
                nf, off = pick_segment(rng, files, TOTAL, "train")
                at = int(rng.integers(0, TOTAL - SR + 1))
                if it.path is None:
                    gain, snr = float(np.exp(rng.uniform(np.log(1e-3), np.log(0.3)))), None
                elif rng.random() < 0.25:
                    gain, snr = float(np.exp(rng.uniform(np.log(1e-3), np.log(1e-2)))), None
                else:
                    gain, snr = None, float(rng.uniform(0.0, 25.0))
                js.append((it.path, at, nf, off, gain, snr))
                ys.append(it.label)
                ats.append(at)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            x = np.concatenate(list(ex.map(chunk, [js[i:i + 128] for i in range(0, len(js), 128)])))
        out[f"x_{name}"], out[f"y_{name}"] = x, np.array(ys)
        out[f"at_{name}"] = np.array(ats)
        print(f"{name}: {x.shape} in {time.time() - t0:.0f} s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    print("saved", args.out)


if __name__ == "__main__":
    main()

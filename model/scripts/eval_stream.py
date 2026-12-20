# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Accuracy of the integer delta-GRU behind the chip's trigger and decision window on
# continuous audio (TASKS T07). Each test clip is placed 1 s into a 3 s stream of background noise
# (Speech Commands _background_noise_ files) and the stream goes through the bit-exact front end, so
# the keyword sits inside continuous noise as it would on the chip. Noise-only streams measure false
# triggers and false wakes.
#
# Scenarios: quiet (noise gain 0.003, a quiet room) and snr10 (noise scaled to 10 dB below the clip).
# Triggers: "abs" is the rule in dw_gru_top today (energy above a fixed level). "floor" compares the
# energy with a tracked noise floor (falls at once to a lower energy, rises by `rise` a frame).
#
# Features are cached in --cache, the sweep then takes minutes.
# Usage: python scripts/eval_stream.py --data <gscd_dir> --ckpt runs/deltagru_v2/theta_0.1.pt \
#          --cache ../../datasets/dw_stream_test.npz --out runs/deltagru_v2/stream_eval.json

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dwmodel import DEFAULT_SPEC as S  # noqa: E402
from dwmodel.features import features_from_pcm  # noqa: E402
from dwmodel.filterbank import design_filterbank  # noqa: E402
from dwmodel.gru_int import IntGru  # noqa: E402
from dwmodel.gscd import CLASSES, SR, build_split, read_wav  # noqa: E402
from dwmodel.pdm import cic_decimate, cic_to_pcm, pcm_to_pdm  # noqa: E402

LEVEL, GAIN = 0.5, 0          # as in extract_features.py
STREAM_S, AT_S = 3, 1
SILENCE, UNKNOWN, N_KW = CLASSES.index("_silence_"), CLASSES.index("_unknown_"), 10


def make_audio(job):
    path, noise_file, off, scenario = job
    _, n = wavfile.read(noise_file)
    n = n.astype(np.float64) / 32768.0
    n = n[off:off + STREAM_S * SR]
    n = n / (np.sqrt(np.mean(n ** 2)) + 1e-12)          # unit RMS
    a = np.zeros(STREAM_S * SR)
    if path is not None:
        c = read_wav(Path(path))
        a[AT_S * SR:(AT_S + 1) * SR] = c
        c_rms = np.sqrt(np.mean(c ** 2)) + 1e-12
    else:
        c_rms = 0.05
    g = 0.003 if scenario == "quiet" else c_rms / np.sqrt(10.0)
    return np.clip(a + g * n, -1.0, 1.0)


def chunk_features(jobs):
    coefs = design_filterbank(S)
    pcm = np.stack([cic_to_pcm(cic_decimate(pcm_to_pdm(make_audio(j), LEVEL, S), S), GAIN, S) for j in jobs])
    return features_from_pcm(pcm, coefs, S).astype(np.uint8)


def build_cache(data: Path, cache: Path, n_clips: int, n_noise: int, jobs: int):
    rng = np.random.default_rng(2027)
    test = [it for it in build_split(data)["test"] if it.label != SILENCE]
    pick = sorted(rng.choice(len(test), size=min(n_clips, len(test)), replace=False))
    noises = sorted(str(p) for p in (data / "_background_noise_").glob("*.wav"))
    lens = [wavfile.read(f)[1].shape[0] for f in noises]
    out = {}
    for scenario in ("quiet", "snr10"):
        js, labels = [], []
        for i in pick:
            k = int(rng.integers(len(noises)))
            js.append((test[i].path, noises[k], int(rng.integers(0, lens[k] - STREAM_S * SR)), scenario))
            labels.append(test[i].label)
        for _ in range(n_noise):
            k = int(rng.integers(len(noises)))
            js.append((None, noises[k], int(rng.integers(0, lens[k] - STREAM_S * SR)), scenario))
            labels.append(-1)
        t0 = time.time()
        chunks = [js[i:i + 64] for i in range(0, len(js), 64)]
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            out[f"x_{scenario}"] = np.concatenate(list(ex.map(chunk_features, chunks)))
        out[f"y_{scenario}"] = np.array(labels)
        print(f"{scenario}: {out[f'x_{scenario}'].shape} in {time.time() - t0:.0f} s", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)


def trigger(e, mode, level, need, rise):
    """Index of the trigger frame, or None. e: energy per frame."""
    cnt, floor = 0, e[0]
    for f in range(len(e)):
        if mode == "floor":
            floor = e[f] if e[f] < floor else floor + rise
            hit = e[f] - floor > level
        else:
            hit = e[f] > level
        cnt = cnt + 1 if hit else 0
        if cnt >= need:
            return f
    return None


def evaluate(m, x, y, mode, level, need, pre, rise, length):
    off = np.asarray(m.offset, dtype=np.int64)
    e = (x.astype(np.int64) - off).sum(axis=2)
    wins, owner = [], []
    for i in range(len(x)):
        f = trigger(e[i], mode, level, need, rise)
        if f is None:
            continue
        s = f - min(pre, f, 8)
        if s + length <= x.shape[1]:
            wins.append(x[i, s:s + length])
            owner.append(i)
    pred = np.full(len(x), SILENCE)
    if wins:
        pred[owner] = m.run(np.stack(wins)).argmax(1)
    kw, noise = y >= 0, y < 0
    k10 = (y >= 0) & (y < N_KW)
    trig = np.zeros(len(x), bool)
    trig[owner] = True
    return {"keyword_acc": float((pred[k10] == y[k10]).mean()),
            "acc_11class": float((pred[kw] == y[kw]).mean()),
            "keyword_triggered": float(trig[k10].mean()),
            "noise_false_trigger": float(trig[noise].mean()),
            "noise_false_wake": float((pred[noise] < N_KW).mean()),
            "unknown_false_wake": float((pred[y == UNKNOWN] < N_KW).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("../../datasets/speech_commands_v0.02"))
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--clips", type=int, default=1500)
    ap.add_argument("--noise", type=int, default=400)
    ap.add_argument("--jobs", type=int, default=20)
    args = ap.parse_args()

    if not args.cache.exists():
        build_cache(args.data, args.cache, args.clips, args.noise, args.jobs)
    d = np.load(args.cache)
    m = IntGru.from_checkpoint(torch.load(args.ckpt, map_location="cpu", weights_only=False))
    off = np.asarray(m.offset, dtype=np.int64)
    length = 62

    summary = {}
    for scen in ("quiet", "snr10"):
        x, y = d[f"x_{scen}"], d[f"y_{scen}"]
        e = (x.astype(np.int64) - off).sum(axis=2)
        print(f"[{scen}] energy: noise streams median {np.median(e[y < 0]):.0f} p99 {np.percentile(e[y < 0], 99):.0f}, "
              f"keyword streams median of max {np.median(e[y >= 0].max(axis=1)):.0f}")
        # oracle: the window placed on the clip itself (frames 62..123) and the window
        # starting 8 frames early, to separate trigger errors from noise errors
        k = y >= 0
        k10 = (y >= 0) & (y < N_KW)
        oracle = {}
        for lead in (0, 8):
            p = m.run(x[k, 62 - lead:124 - lead]).argmax(1)
            oracle[f"lead{lead}"] = float((p[y[k] < N_KW] == y[k10]).mean())
        print(f"[{scen}] oracle window keyword accuracy {oracle}")
        rows = []
        grid = [("abs", lv, nd, pr, 0) for lv, nd, pr in itertools.product((0, 100, 200, 300, 400, 600), (1, 2, 3), (2, 4, 6))]
        grid += [("floor", lv, nd, pr, rs) for lv, nd, pr, rs in
                 itertools.product((60, 100, 150, 200, 300), (1, 2, 3), (2, 4, 6), (1, 4))]
        for mode, lv, nd, pr, rs in grid:
            r = {"mode": mode, "level": lv, "need": nd, "pre": pr, "rise": rs,
                 **evaluate(m, x, y, mode, lv, nd, pr, rs, length)}
            rows.append(r)
        ok = [r for r in rows if r["noise_false_wake"] <= 0.01]
        for mode in ("abs", "floor"):
            cand = [r for r in ok if r["mode"] == mode] or [r for r in rows if r["mode"] == mode]
            b = max(cand, key=lambda r: r["keyword_acc"])
            print(f"[{scen}] best {mode}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                                         for k, v in b.items()))
        summary[scen] = {"oracle": oracle, "sweep": rows}
    if args.out:
        args.out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

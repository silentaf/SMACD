# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Accuracy of the integer delta-GRU behind the chip's trigger and decision window on
# continuous audio (TASKS T07). Each test clip is placed 1 s into a 3 s stream of background noise
# (the test part of the Speech Commands _background_noise_ files, dwmodel/noise.py) and the stream goes through the bit-exact front end, so
# the keyword sits inside continuous noise as it would on the chip. Noise-only streams measure false
# triggers and false wakes.
#
# Scenarios: quiet (noise gain 0.003, a quiet room), snr20 and snr10 (noise 20 or 10 dB below the clip).
# Triggers: "abs" is the rule in dw_gru_top today (energy above a fixed level). "floor" compares the
# energy with a tracked noise floor (falls at once to a lower energy, rises by `rise` a frame).
#
# Features are cached in --cache, the sweep then takes minutes.
# Usage: python scripts/eval_stream.py --data <gscd_dir> --ckpt runs/deltagru_v2/theta_0.1.pt [more checkpoints] \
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dwmodel import DEFAULT_SPEC as S  # noqa: E402
from dwmodel.features import features_from_pcm  # noqa: E402
from dwmodel.filterbank import design_filterbank  # noqa: E402
from dwmodel.gru_int import IntGru  # noqa: E402
from dwmodel.gscd import CLASSES, SR, build_split, read_wav  # noqa: E402
from dwmodel.noise import mix, noise_files, pick_segment  # noqa: E402
from dwmodel.pdm import cic_decimate, cic_to_pcm, pcm_to_pdm  # noqa: E402

LEVEL, GAIN = 0.5, 0          # as in extract_features.py
STREAM_S, AT_S = 3, 1
SCENARIOS = ("quiet", "snr20", "snr10")
SILENCE, UNKNOWN, N_KW = CLASSES.index("_silence_"), CLASSES.index("_unknown_"), 10


def make_audio(job):
    path, noise_file, off, scenario = job
    clip = read_wav(Path(path)) if path is not None else None
    if scenario == "quiet":
        return mix(clip, AT_S * SR, STREAM_S * SR, noise_file, off, gain=0.003)
    return mix(clip, AT_S * SR, STREAM_S * SR, noise_file, off, snr_db=float(scenario[3:]))


def chunk_features(jobs):
    coefs = design_filterbank(S)
    pcm = np.stack([cic_to_pcm(cic_decimate(pcm_to_pdm(make_audio(j), LEVEL, S), S), GAIN, S) for j in jobs])
    return features_from_pcm(pcm, coefs, S).astype(np.uint8)


def build_cache(data: Path, cache: Path, n_clips: int, n_noise: int, jobs: int):
    rng = np.random.default_rng(2027)
    test = [it for it in build_split(data)["test"] if it.label != SILENCE]
    pick = sorted(rng.choice(len(test), size=min(n_clips, len(test)), replace=False))
    files = noise_files(data)
    out = {}
    for scenario in SCENARIOS:
        js, labels = [], []
        for i in pick:
            js.append((test[i].path, *pick_segment(rng, files, STREAM_S * SR, "test"), scenario))
            labels.append(test[i].label)
        for _ in range(n_noise):
            js.append((None, *pick_segment(rng, files, STREAM_S * SR, "test"), scenario))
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
    ap.add_argument("--ckpt", required=True, type=Path, nargs="+")
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--clips", type=int, default=1500)
    ap.add_argument("--noise", type=int, default=400)
    ap.add_argument("--jobs", type=int, default=20)
    args = ap.parse_args()

    if not args.cache.exists():
        build_cache(args.data, args.cache, args.clips, args.noise, args.jobs)
    d = np.load(args.cache)
    length = 62
    grid = [("abs", lv, nd, pr, 0) for lv, nd, pr in itertools.product((0, 100, 200, 300, 400, 600), (1, 2, 3), (2, 4, 6))]
    grid += [("floor", lv, nd, pr, rs) for lv, nd, pr, rs in
             itertools.product((60, 100, 150, 200, 300), (1, 2, 3), (2, 4, 6), (1, 4))]

    summary = {}
    for ck_path in args.ckpt:
        m = IntGru.from_checkpoint(torch.load(ck_path, map_location="cpu", weights_only=False))
        off = np.asarray(m.offset, dtype=np.int64)
        res = {}
        for scen in SCENARIOS:
            x, y = d[f"x_{scen}"], d[f"y_{scen}"]
            k, k10 = y >= 0, (y >= 0) & (y < N_KW)
            # oracle: the window placed on the clip itself (frames 62..123) and 8 frames early,
            # to separate trigger errors from noise errors
            oracle = {}
            for lead in (0, 8):
                p = m.run(x[k, 62 - lead:124 - lead]).argmax(1)
                oracle[f"lead{lead}"] = float((p[y[k] < N_KW] == y[k10]).mean())
            rows = [{"mode": mo, "level": lv, "need": nd, "pre": pr, "rise": rs,
                     **evaluate(m, x, y, mo, lv, nd, pr, rs, length)} for mo, lv, nd, pr, rs in grid]
            chip = next(r for r in rows if (r["mode"], r["level"], r["need"], r["pre"]) == ("abs", 200, 3, 6))
            ok = [r for r in rows if r["noise_false_wake"] <= 0.01]
            best = {mo: max([r for r in ok if r["mode"] == mo] or [r for r in rows if r["mode"] == mo],
                            key=lambda r: r["keyword_acc"]) for mo in ("abs", "floor")}
            print(f"{ck_path} [{scen}] oracle {oracle['lead0']:.3f}, chip default (abs 200/3/6) keyword "
                  f"{chip['keyword_acc']:.3f} noise wake {chip['noise_false_wake']:.3f} unknown wake "
                  f"{chip['unknown_false_wake']:.3f}, best abs {best['abs']['keyword_acc']:.3f} "
                  f"({best['abs']['level']}/{best['abs']['need']}/{best['abs']['pre']}), best floor "
                  f"{best['floor']['keyword_acc']:.3f}", flush=True)
            res[scen] = {"oracle": oracle, "chip_default": chip, "best": best, "sweep": rows}
        summary[str(ck_path)] = res
    if args.out:
        args.out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

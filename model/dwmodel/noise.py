# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Background-noise mixing for noise-robust training and the stream evaluation.
# The six Speech Commands _background_noise_ files are split in time: the first 75% of each file
# feeds training and validation, the last 25% the test streams, so no test noise is seen in training.

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.io import wavfile

TRAIN_PART = 0.75


@lru_cache(maxsize=None)
def noise_wave(path: str) -> np.ndarray:
    _, n = wavfile.read(path)
    return n.astype(np.float64) / 32768.0


def noise_files(root: Path) -> list[str]:
    return sorted(str(p) for p in (Path(root) / "_background_noise_").glob("*.wav"))


def pick_segment(rng: np.random.Generator, files: list[str], n: int, part: str) -> tuple[str, int]:
    """A random noise file and an offset for n samples inside the train or test part."""
    f = files[int(rng.integers(len(files)))]
    total = noise_wave(f).shape[0]
    cut = int(total * TRAIN_PART)
    lo, hi = (0, cut - n) if part == "train" else (cut, total - n)
    return f, int(rng.integers(lo, hi))


def unit_rms(x: np.ndarray) -> np.ndarray:
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)


def mix(clip: np.ndarray | None, at: int, total: int, noise_file: str, offset: int,
        gain: float | None = None, snr_db: float | None = None) -> np.ndarray:
    """clip placed at sample `at` of a `total`-sample stream of noise. The noise has unit RMS and
    is scaled by `gain`, or set `snr_db` below the clip's RMS."""
    a = np.zeros(total)
    c_rms = 0.05
    if clip is not None:
        a[at:at + len(clip)] = clip
        c_rms = float(np.sqrt(np.mean(clip ** 2))) + 1e-12
    g = gain if gain is not None else c_rms * 10.0 ** (-snr_db / 20.0)
    n = unit_rms(noise_wave(noise_file)[offset:offset + total])
    return np.clip(a + g * n, -1.0, 1.0)

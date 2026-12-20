# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Google Speech Commands v2, 12-class split (10 keywords, unknown, silence).
# The split follows the dataset's validation_list.txt and testing_list.txt.
# Unknown and silence are each sized to about 1/12 of a split, chosen with a fixed seed.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

KEYWORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
CLASSES = KEYWORDS + ["_unknown_", "_silence_"]
SR = 16000


@dataclass
class Item:
    path: str | None      # None for silence
    label: int
    noise_file: str | None = None
    noise_offset: int = 0
    noise_gain: float = 0.0


def read_wav(path: Path) -> np.ndarray:
    sr, x = wavfile.read(path)
    if sr != SR:
        raise ValueError(f"{path}: sample rate {sr}")
    x = x.astype(np.float64) / 32768.0
    if len(x) < SR:
        x = np.pad(x, (0, SR - len(x)))
    return x[:SR]


def build_split(root: Path, seed: int = 2027) -> dict[str, list[Item]]:
    root = Path(root)
    val = set((root / "validation_list.txt").read_text().split())
    test = set((root / "testing_list.txt").read_text().split())
    words = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("_"))
    rng = np.random.default_rng(seed)
    splits: dict[str, list[Item]] = {"train": [], "val": [], "test": []}
    unknown: dict[str, list[Item]] = {"train": [], "val": [], "test": []}
    for w in words:
        for f in sorted((root / w).glob("*.wav")):
            rel = f"{w}/{f.name}"
            s = "test" if rel in test else "val" if rel in val else "train"
            if w in KEYWORDS:
                splits[s].append(Item(str(f), KEYWORDS.index(w)))
            else:
                unknown[s].append(Item(str(f), CLASSES.index("_unknown_")))
    noises = sorted(str(p) for p in (root / "_background_noise_").glob("*.wav"))
    for s in splits:
        n_kw = len(splits[s])
        n_extra = n_kw // 10
        pick = rng.choice(len(unknown[s]), size=min(n_extra, len(unknown[s])), replace=False)
        splits[s] += [unknown[s][i] for i in sorted(pick)]
        for _ in range(n_extra):
            nf = noises[rng.integers(len(noises))]
            n_len = wavfile.read(nf)[1].shape[0]
            splits[s].append(Item(None, CLASSES.index("_silence_"), nf,
                                  int(rng.integers(0, n_len - SR)), float(rng.uniform(0.0, 0.5))))
    return splits


def load_audio(item: Item) -> np.ndarray:
    if item.path is not None:
        return read_wav(Path(item.path))
    sr, x = wavfile.read(item.noise_file)
    x = x.astype(np.float64) / 32768.0
    return item.noise_gain * x[item.noise_offset : item.noise_offset + SR]

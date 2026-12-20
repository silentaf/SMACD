# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Write golden test vectors for the Tier 0 RTL testbenches.
# Each stimulus produces one .npz with every intermediate signal, so a
# cocotb test can check the CIC, the PCM conversion, the filterbank and
# the features separately.
#
# Usage: python scripts/gen_vectors.py --out <dir>

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dwmodel import DEFAULT_SPEC as S  # noqa: E402
from dwmodel.features import frame_energy, log2_q53  # noqa: E402
from dwmodel.filterbank import design_filterbank, iir_bank  # noqa: E402
from dwmodel.pdm import cic_decimate, cic_to_pcm, pcm_to_pdm  # noqa: E402


def stimuli(seconds: float):
    n = int(S.fs * seconds)
    t = np.arange(n) / S.fs
    rng = np.random.default_rng(7)
    yield "sine_1k", 0.8 * np.sin(2 * np.pi * 1000 * t)
    yield "chirp", np.sin(2 * np.pi * (100 * t + 2900 * t ** 2 / seconds))
    yield "noise", np.clip(rng.normal(0, 0.3, n), -1, 1)
    yield "silence", np.zeros(n)
    yield "quiet_sine", 1e-3 * np.sin(2 * np.pi * 300 * t)   # about -60 dBFS speech level


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seconds", type=float, default=0.25)
    ap.add_argument("--gain", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    coefs = design_filterbank(S)
    index = {}
    for name, audio in stimuli(args.seconds):
        bits = pcm_to_pdm(audio, 0.5, S)
        cic = cic_decimate(bits, S)
        pcm = cic_to_pcm(cic, args.gain, S)
        y = iir_bank(pcm, coefs, S)
        energy = frame_energy(y, S)
        feats = log2_q53(energy, S)
        np.savez_compressed(args.out / f"{name}.npz", pdm=bits, cic=cic, pcm=pcm, y=y,
                            energy=energy, features=feats)
        index[name] = {"pdm_bits": int(len(bits)), "pcm": int(len(pcm)), "frames": int(len(feats))}
    np.savez(args.out / "coefs.npz", b=coefs.b, a1=coefs.a1, a2=coefs.a2, f0_hz=coefs.f0_hz, q=coefs.q)
    (args.out / "index.json").write_text(json.dumps(
        {"gain": args.gain, "spec": {k: getattr(S, k) for k in S.__dataclass_fields__}, "vectors": index},
        indent=2))
    print(f"wrote {len(index)} vector sets to {args.out}")


if __name__ == "__main__":
    main()

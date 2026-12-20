# DeltaWake golden model

Bit-exact Python reference for the DeltaWake chip. The RTL must produce the same integers as this model for every input. Each module states its bit-exact contract at the top of the file.

- `dwmodel/spec.py`: every fixed-point parameter
- `dwmodel/pdm.py`: PDM stimulus (a C sigma-delta modulator standing in for the microphone) and the CIC decimator
- `dwmodel/filterbank.py`: coefficient design and the IIR band-pass bank
- `dwmodel/features.py`: frame energy, log compression, the complete Tier 0 front end
- `tests/`: unit tests, including loop-level reference models that mirror the RTL schedule
- `dwmodel/deltagru.py`, `dwmodel/gru_int.py`: delta-GRU training model and its bit-exact integer version (the contract for `macros/dw_gru`)
- `dwmodel/weights_image.py`: SRAM image of the integer model

## Setup

```sh
python3 -m venv ../.venv-deltawake
../.venv-deltawake/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
../.venv-deltawake/bin/pip install -r requirements.txt
```

The C modulator is compiled with `gcc` on first use into `build/`.

## Test

```sh
make test          # from model/
```

## Training and evaluation

Speech Commands v0.02, 12 classes (10 keywords, unknown, silence). Paths are relative to `model/`, the dataset and the features live outside the repository in `../../datasets/`.

```sh
P=../../.venv-deltawake/bin/python
$P scripts/extract_features.py --data ../../datasets/speech_commands_v0.02 --out ../../datasets/dw_features_v0.npz
$P scripts/train_baseline.py --features ../../datasets/dw_features_v0.npz       # float GRU, runs/baseline_h64/
$P scripts/train_deltagru.py --features ../../datasets/dw_features_v0.npz --baseline runs/baseline_h64/model.pt
$P scripts/eval_int.py --features ../../datasets/dw_features_v0.npz --ckpt runs/deltagru_v2/theta_0.1.pt
$P scripts/eval_stream.py --ckpt runs/deltagru_v2/theta_0.1.pt --cache ../../datasets/dw_stream_test.npz
$P scripts/gen_gru_vectors.py                    # test vectors for macros/dw_gru
```

Results of the integer model, delta thresholds TX 3 and TH 12:

| Test | Keyword accuracy |
|---|---|
| Aligned 1 s clips, 12 classes | 91.5% |
| Keyword 1 s into 3 s of quiet background noise, chip trigger and window (level 200, 3 frames, 6 pre-trigger frames) | 83.7% (ideal window 86.2%) |
| Same at 10 dB SNR, energy trigger | 44.9% (ideal window 68.3%) |
| Same at 10 dB SNR, noise-floor tracker trigger (not in RTL) | 60.2% |

No noise-only stream (400 per scenario) caused a wake with the energy trigger. The model was trained without added noise, which explains the drop at 10 dB SNR (`doc/known-gaps.md`).

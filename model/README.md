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
$P scripts/eval_int.py --features ../../datasets/dw_features_v0.npz --ckpt runs/deltagru_v3/theta_0.1.pt
$P scripts/extract_noisy.py --out ../../datasets/dw_features_noisy_v1.npz
$P scripts/train_noisy.py --clean ../../datasets/dw_features_v0.npz --noisy ../../datasets/dw_features_noisy_v1.npz --init runs/deltagru_v2/theta_0.1.pt --out runs/deltagru_v3
$P scripts/eval_stream.py --ckpt runs/deltagru_v2/theta_0.1.pt runs/deltagru_v3/theta_0.1.pt --cache ../../datasets/dw_stream_test.npz
$P scripts/gen_gru_vectors.py --features ../../datasets/dw_features_v0.npz --ckpt runs/deltagru_v3/theta_0.1.pt --out ../macros/dw_gru/testbenches/vectors/gru_trained.npz
```

The chip model is `runs/deltagru_v3/theta_0.1.pt`: the clean model `deltagru_v2` fine-tuned on clean clips plus noisy streams (`scripts/extract_noisy.py`, `scripts/train_noisy.py`, `dwmodel/noise.py`). The six background-noise files are split in time, the first 75% for training and the last 25% for the test streams.

Integer model, delta thresholds TX 3 and TH 12, test split:

| Test | v2 (clean training) | v3 (noise training) |
|---|---|---|
| Aligned 1 s clips, 12 classes | 91.5% | 92.0% |
| MACs kept by the delta rule | 25.1% | 24.4% |

Stream test (`scripts/eval_stream.py`): each of 1500 test words placed 1 s into 3 s of held-out background noise, bit-exact front end, the `dw_gru_top` trigger and window. Keyword accuracy (10 keywords), with the ideal window (placed on the clip) in parentheses:

| Scenario | v2, absolute trigger (level 200, 3 frames) | v3, noise-floor trigger (chip default: level 200, 2 frames, rise 4) |
|---|---|---|
| Quiet room | 84.3% (85.5%) | 88.8% (89.7%) |
| 20 dB SNR | 66.7% (81.9%) | 87.2% (89.1%) |
| 10 dB SNR | 16.8% (68.4%) | 79.9% (84.1%) |

None of the 400 noise-only streams per scenario caused a wake with the chip default. Unknown words end as a wake in 23%, 25% and 37% of cases (quiet, 20 dB, 10 dB), see `doc/known-gaps.md`.

# DeltaWake golden model

Bit-exact Python reference for the DeltaWake chip. The RTL must produce the same integers as this model for every input. Each module states its bit-exact contract at the top of the file.

- `dwmodel/spec.py`: every fixed-point parameter
- `dwmodel/pdm.py`: PDM stimulus (a C sigma-delta modulator standing in for the microphone) and the CIC decimator
- `dwmodel/filterbank.py`: coefficient design and the IIR band-pass bank
- `dwmodel/features.py`: frame energy, log compression, the complete Tier 0 front end
- `tests/`: unit tests, including loop-level reference models that mirror the RTL schedule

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

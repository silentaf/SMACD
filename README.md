# DeltaWake

An always-on microphone-to-keyword chip in IHP SG13G2 130 nm, built with open-source tools only. A PDM MEMS microphone connects directly to the chip. A programmable 16-channel IIR filterbank computes log-energy features, and a temporal-sparsity delta-GRU classifies them. A wake pin rises when a keyword is heard. Entry to the SMACD 2027 Open-Source Design Challenge.

Every block has a bit-exact Python golden model in [`model/dwmodel`](model/dwmodel), and the RTL is checked against it sample for sample.

> [!IMPORTANT]
> Tested with the [IIC-OSIC-TOOLS](https://github.com/iic-jku/IIC-OSIC-TOOLS) container tag `2026.12` (IHP Open-PDK commit `141fa84`, LibreLane, Yosys 0.71, Verilator 5.054). Other tags may not work.


## Status

| Part | State | Evidence |
|---|---|---|
| Golden model | done | 20 pytest tests, CI on every push |
| Keyword model | done | Google Speech Commands v2, 12 classes, on the chip's own features: floating-point GRU 92.5 %, bit-exact integer delta-GRU 92.0 % with 24 % of the dense multiply-accumulates (noise-trained v3). On simulated continuous audio with the chip's trigger: 88.8 % of keywords in a quiet room, 79.9 % at 10 dB SNR, no wakes from noise alone (`model/README.md`) |
| Tier 0 RTL: PDM, CIC, filterbank, features, SPI, registers | done | cocotb bit-exact against the golden model (8 unit and 3 system tests), Verilator lint clean |
| Tier 0 macro `dw_frontend` | hardened | see [macros/dw_frontend/README.md](macros/dw_frontend/README.md) |
| Tier 0 chip: pad ring, core, `mic_clk` gate | signed off, tag `v0.1` | LVS match, 0 routing DRC, 0 LibreLane antenna, setup slack +151.7 ns and hold slack +0.047 ns over three corners, chip cocotb on the gate-level netlist 3 of 3. Full-chip KLayout DRC with logo and fill: 0 density violations, the remaining markers are inside the template and IHP pad cells ([doc/known-gaps.md](doc/known-gaps.md)) |
| Tier 1: delta-GRU RTL with SRAM weights, wake pin | RTL done, chip integration in progress | `macros/dw_gru`: cocotb bit-exact against [`model/dwmodel/gru_int.py`](model/dwmodel/gru_int.py) |
| FPGA prototype on the PYNQ-Z2 | not started | plan in [TASKS.md](TASKS.md) (T14) |

The task list with owners and dates is [TASKS.md](TASKS.md). What is missing or simplified is listed in [doc/known-gaps.md](doc/known-gaps.md), and the steps that need a person are in [doc/manual-steps.md](doc/manual-steps.md).


## Chip at a glance

| | |
|---|---|
| Technology | IHP SG13G2 130 nm, open PDK |
| Die | 2.2 × 2.2 mm (4.84 mm² with the pad frame), 32 pads, QFN-32. Tier 0 (`v0.1`) used 2.0 × 2.0 mm |
| Supplies | 1.2 V core, 3.3 V I/O |
| Clock | 1.024 MHz, one domain, shared with the microphone |
| Features | 16 log-energy channels (mel spaced, 100 Hz to 6 kHz) every 16 ms |
| Classifier | integer delta-GRU, 12 keyword classes, weights in four IHP SRAM macros (2 × 2048x32, 256x32, 64x64), wake pin |
| Host interface | SPI mode 0 (up to 128 kHz), interrupt pin, frame pin, 8-bit debug bus |

Design documents: [architecture, fixed-point formats and register map](doc/deltawake_architecture.md), [specifications](doc/specifications.md), [pinout](doc/pinout.md), [floorplan](doc/floorplan.md).


## Reproduce

Everything except the model training runs in the container. [`scripts/in_container.sh`](scripts/in_container.sh) runs one command in it with the PDK selected, from the folder you call it in.

```sh
docker pull hpretl/iic-osic-tools:2026.12
git clone https://github.com/silentaf/SMACD.git deltawake && cd deltawake
```

Golden model tests (host Python 3.12 with the packages in [`model/requirements.txt`](model/requirements.txt)):

```sh
make -C model test PYTHON=python3
```

Front-end macro, from `macros/dw_frontend/`:

```sh
../../scripts/in_container.sh make lint-verilog-all   # Verilator lint
../../scripts/in_container.sh make sim-rtl-cocotb     # system test against the golden model
../../scripts/in_container.sh make librelane          # RTL to GDS with Magic and KLayout DRC, LVS (about 1 h)
../../scripts/in_container.sh make copy-final         # copy the views the chip uses to final/
../../scripts/in_container.sh make sim-gl-cocotb      # the same tests on the gate-level netlist
```

Chip, from the repository root:

```sh
scripts/in_container.sh make sim-rtl-cocotb           # chip RTL, driven only through the pads
scripts/in_container.sh make librelane                # chip RTL to GDS with sign-off DRC and LVS
scripts/in_container.sh make copy-reports copy-gds copy-netlist
scripts/in_container.sh make add-logo-fill             # logo on TopMetal2 and metal fill
scripts/in_container.sh make klayout-drc-regular       # full-chip KLayout DRC (about 35 min)
scripts/in_container.sh make sim-gl-cocotb            # chip gate-level simulation
```

Keyword model (needs a GPU for reasonable run times, see [model/README.md](model/README.md)): download Speech Commands v2, then `model/scripts/extract_features.py`, `train_baseline.py`, `train_deltagru.py` and `eval_int.py`.


## Repository layout

| Path | Contents |
|---|---|
| [`model/`](model/) | golden model (`dwmodel`), training, evaluation and vector-generation scripts, tests |
| [`macros/dw_frontend/`](macros/dw_frontend/) | Tier 0 macro: RTL, LibreLane config and constraints, cocotb and Verilog testbenches, hardened views in `final/` |
| [`rtl/`](rtl/) | chip top level: pad ring (`deltawake_top.sv`) and core (`deltawake_core.sv`) |
| [`flow/librelane/`](flow/librelane/) | chip LibreLane config, SDC, power grid |
| [`testbenches/cocotb/`](testbenches/cocotb/) | chip testbench |
| [`packaging/`](packaging/) | QFN-32 bond plan |
| [`doc/`](doc/) | design documents, upstream issues, known gaps |
| [`ip/`](ip/) | bondpad and the IHP IO cell data |

The chip flow, the Makefile conventions and the container setup come from the [ihp-sg13g2-ams-chip-template](https://github.com/iic-jku/ihp-sg13g2-ams-chip-template) at commit `789d094`. Its example macros and logos were removed. `make help` lists every target. [AGENTS.md](AGENTS.md) summarises the conventions.


## Open-source tool fixes

Two incompatibilities between the template and container `2026.12` were found and fixed locally: Magic DRC refuses the template's `-f "*"` pattern, and the PDK now ships gzipped liberty files. Details and upstream status are in [doc/upstream.md](doc/upstream.md).


## License

Source files carry SPDX headers, and [`REUSE.toml`](REUSE.toml) covers the rest. `reuse lint` runs in CI.

- DeltaWake sources: Apache-2.0
- Files from the template: Apache-2.0 WITH SHL-2.1 (Solderpad Hardware License v2.1, see [`LICENSE`](LICENSE))
- Documentation and figures written for DeltaWake: CC-BY-4.0
- IHP IO cell data in `ip/sg13g2_io_custom/`: its original license

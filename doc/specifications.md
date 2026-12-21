# Chip Specifications

DeltaWake from the chip designer's point of view: what it contains, how it behaves, and where each part is configured. The numbers are read from the design files. Mirror any change here.

Related documents:
- Architecture, fixed-point formats, register map: [deltawake_architecture.md](deltawake_architecture.md)
- Pinout: [pinout.md](pinout.md)
- Floorplan: [floorplan.md](floorplan.md)

## Where things live

| Topic | File |
|---|---|
| Golden model (bit-exact, Python) | [model/dwmodel/](../model/dwmodel/) |
| Front end and SPI RTL | [macros/dw_frontend/rtl/](../macros/dw_frontend/rtl/) |
| Front end hardening | [macros/dw_frontend/flow/librelane/config.yaml](../macros/dw_frontend/flow/librelane/config.yaml) |
| Padframe | [rtl/deltawake_top.sv](../rtl/deltawake_top.sv) |
| Core (macro instances, clock gate) | [rtl/deltawake_core.sv](../rtl/deltawake_core.sv) |
| Pad lists, macro placement, corners | [flow/librelane/config.yaml](../flow/librelane/config.yaml) |
| Power distribution | [flow/librelane/pdn_cfg.tcl](../flow/librelane/pdn_cfg.tcl) |
| Timing constraints | [flow/librelane/deltawake_top.sdc](../flow/librelane/deltawake_top.sdc) |
| Chip testbench (pads only) | [testbenches/cocotb/deltawake_top_tb.py](../testbenches/cocotb/deltawake_top_tb.py) |
| Build automation | [Makefile](../Makefile) (see `make help`) |

## Overview

| Parameter | Value |
|---|---|
| Technology | IHP SG13G2 (130 nm CMOS, Open-PDK) |
| Die area | 2.2 mm × 2.2 mm (4.84 mm²): `DIE_AREA: [0, 0, 2200, 2200]`. Tier 0 (`v0.1`): 2.0 mm × 2.0 mm |
| Core area | 1.47 mm × 1.47 mm: `CORE_AREA: [365, 365, 1835, 1835]` |
| Clock | 1.024 MHz in operation. Timing is closed at 200 ns (`CLOCK_PERIOD: 200`), a 4.9× margin |
| Core supply | 1.2 V |
| I/O supply | 3.3 V |
| Bondpads | 32 (8 per side), see [pinout.md](pinout.md) |
| Package | QFN-32 |
| STA corners | `nom_fast_1p32V_m40C`, `nom_typ_1p20V_25C`, `nom_slow_1p08V_125C` (1.2 V ± 10 %) |
| Default STA corner | `nom_typ_1p20V_25C` |

The template's 1.5 V and 1.65 V corners are dropped because the core never runs above 1.32 V. With them, hold repair at the 1.65 V fast corner doubled the number of delay buffers in the front end.

## On-die blocks

| Block | Cell | Status | Role |
|---|---|---|---|
| Front end | `dw_frontend_top` (hard macro) | Tier 0, hardened | PDM input, 4th-order CIC (R = 64), 16-band IIR filterbank, log2 frame energy (16 features per 16 ms), SPI slave, register file |
| Microphone clock gate | `sg13g2_lgcp_1` in `dw_clkgate` | Tier 0 | Glitch-free `mic_clk` output, enabled by `CTRL[3]` |
| Delta-GRU and SRAMs | `dw_gru_top` (flat logic) and 4 IHP SRAM macros | Tier 1 | 16-input, 64-unit delta-GRU with 12-class output, weights in 2 × 8 KB SRAM, biases, output layer and decision buffer in 1 KB, pre-activation memory in 512 B, decision window and noise-floor trigger, drives `wake` |

## Functional behaviour

- After reset the front end is on (`CTRL = 0x1`), `mic_clk` is off, and all outputs idle low.
- The host loads nothing for Tier 0. The filterbank coefficients reset to the designed mel-spaced defaults (`dw_defaults.svh`, generated from the model) and can be overwritten over SPI.
- Every 16 ms (16384 clocks) the chip pulses `frame`, updates the four `FEAT` words and sets the new-feature interrupt flag. With `IRQ[0]` set, `irq` goes high until the host writes 1 to `IRQ[16]`.
- With `test_mode = 1`, PCM samples written to `PCM_IN` replace the microphone path, which lets the FPGA harness replay recorded audio bit-exactly.

## Power and reset

- Three VDD/VSS pairs and three IOVDD/IOVSS pairs, on the west, east and north sides.
- The core ring is on TopMetal1 (vertical) and TopMetal2 (horizontal), 15 µm wide, with 5 µm spacing.
- Active-low reset on `rst_n_PAD`. The front end synchronises the release.

# DeltaWake task list

SMACD 2027 Open-Source Design Challenge. Paper and public repository due 19 Feb 2027.

Owners: A = Aman, B = RTL teammate, C = physical-design teammate. Solo means all A, and the realistic scope is M0 to M3 plus part of M4.

Status keys: `[x]` done, `[~]` in progress, `[ ]` open.

## M0: setup and learning, 21 to 27 Dec

- [ ] T00 Buy a PDM MEMS microphone breakout (for example MP34DT01 or SPH0641 based) and jumper wires. No Pico needed: the Zynq ARM is the host.

- [x] T01 Pull IIC-OSIC-TOOLS `2026.12`, clone the JKU template, run `make regression` from a clean clone (C). Passes after two local fixes, see `doc/upstream.md`. Next: file the two upstream issues.
- [~] T02 Take your own small module through full-chip DRC/LVS in the template (C). Covered by T15 and T16: `dw_frontend` is the module.
- [x] T03 Repo created from the template with `make project NAME=deltawake`, licences, CI (A). Public at github.com/silentaf/SMACD. CI: licence check and model tests on every push, the container regression on manual dispatch.
- [ ] T04 Mentor meeting with Dr. Acharya: chip recipient at SVNIT, lab instruments, teammates, travel funding (A)
- [x] T05 Python environment with CUDA PyTorch, Speech Commands v2 downloaded, floating-point baseline (A). GRU-64 on bit-exact chip features: 92.5% test, 93.0% val, 12 classes, 16.5k parameters.

## M1: golden model and spec freeze, 28 Dec to 3 Jan

- [~] T06 Bit-exact fixed-point model of PDM, CIC, IIR bank, log and framing (`model/dwmodel`) (A). Tier 0 and integer delta-GRU done, 19 tests pass. Golden vectors for the GRU still to add to `gen_vectors.py`.
- [~] T07 Delta-GRU trained with quantization-aware training, accuracy versus skip-rate curve (A). Sweep done in fake-quant float (8-bit weights, hard activations): theta 0.1 gives 91.8% test with 4.0x fewer MACs. Integer model `dwmodel/gru_int.py`: 91.5% test, 97.6% prediction agreement with fake quant. Stream evaluation (`scripts/eval_stream.py`, words placed 1 s into 3 s of held-out background noise, bit-exact front end, the RTL window rules). The clean model fell to 16.8% at 10 dB SNR. Noise training (`scripts/train_noisy.py`, model v3) and a noise-floor trigger in `dw_gru_top` give 88.8% quiet, 87.2% at 20 dB, 79.9% at 10 dB, 0 false wakes from noise-only streams, 92.0% on aligned clean clips. Open: rejection of unknown words (23 to 37% end as a wake).
- [x] T08 Freeze `doc/deltawake_architecture.md`, the register map and the pin map (A, B, C). Done 2026-12-20: 2x 2048x32 + 1x 256x32 SRAM, energy-triggered 1 s decision window, die about 2.0 x 2.0 mm. Review with the team before RTL starts.
- [ ] T09 Gate G1: T02 done and model at about 88% or better, else shrink the GRU or the channel count. Accuracy part met (91.8%), T02 open.

## M2: Tier 0 RTL, 4 to 10 Jan

- [x] T10 PDM receiver and CIC decimator, cocotb tests bit-exact against the golden model (B). `macros/dw_frontend/rtl/dw_cic.sv`, 3 of 3 tests, about 0.026 mm².
- [x] T11 Time-shared IIR bank, log energy and framing, tests (B). `dw_feat.sv`, bit-exact on every filter output and feature, 2 of 2 tests, about 0.18 mm².
- [~] T12 SPI slave, register file, interrupt, Tier 0 top level, tests (B). RTL done and verified: `dw_spi.sv`, `dw_regs.sv`, `dw_frontend_top.sv`, system test through the pins (SPI registers, PDM to features against the golden model, PCM test mode), Verilator lint clean, about 0.29 mm² after synthesis. Source lists and pin order done. Still to do: the FPGA board files in `fpga/` (see T14).
- [ ] T13 SymbiYosys checks on the SPI slave and register file (B)
- [ ] T14 Tier 0 on the PYNQ-Z2 with a real PDM mic, compare features with the golden model (A). Two builds: DUT alone with openXC7 (open flow, also targets the Zybo Z7), and the test harness with Vivado, where the Zynq ARM running PYNQ Python is the SPI host and loads weights. Audio replay path: codec line-in, I2S, a sigma-delta modulator in the PL, the DUT PDM input.

## M3: Tier 0 hardened, the valid entry, 11 to 17 Jan

- [~] T15 SDC constraints, LibreLane hardening, STA clean at all corners (C). `dw_frontend` macro: 800 x 800 um, 0 Magic DRC, 0 LVS, 0 antenna, 0 routing DRC. Sign-off at the three 1.2 V corners with 0.1 ns hold uncertainty cut hold buffers from 6308 to 3. Chip top: 2.0 x 2.0 mm, Tier 0 core with the macro and a `mic_clk` clock gate, chip RTL cocotb 3 of 3 through the pads.
- [~] T16 Pad-ring pin-out, full-chip DRC/LVS clean (C). Pin-out done (`doc/pinout.md`, `packaging/config.yaml`), 3 supply sets, 4 mA outputs. Full-chip run next.
- [ ] T17 Gate-level simulation with SDF passes the same tests (B)
- [ ] T18 Tag v0.1, first README, `make reproduce-tier0` (A)
- [ ] T19 Gate G2: everything else waits until Tier 0 is clean

## M4: Tier 1 delta-GRU, 18 Jan to 1 Feb

- [x] T20 Delta encoder: thresholds and memory of the last sent value (A). `macros/dw_gru/rtl/dw_gru_core.sv`, bit-exact with `gru_int.py`.
- [x] T21 Column-wise weight fetch from SRAM, accumulators, hard-sigmoid and hard-tanh, state update (A). 4400 cycles per step.
- [x] T22 Output layer, argmax, wake logic, weight loading over SPI (A, B). `dw_gru_top.sv`: decision window with a noise-floor trigger, wake IRQ and pin. Chip RTL test from PDM audio to the wake pin (`testbenches/cocotb/deltawake_top_tb.py`, `test_wake_from_audio`).
- [~] T23 SRAM macro behavioural model, then integration of the real macros (C). The IHP macro models (`FUNCTIONAL`) are used in simulation. Chip layout with the 4 macros on a 2.2 mm die: LVS clean, 0 routing DRC, 0 antenna, setup +151.5 ns. Hold was 0.04 ns short at 16 SRAM C and M inputs after detailed routing. Next run uses `flow/librelane/deltawake_top.pnr.sdc` (0.3 ns extra hold uncertainty at the SRAM clock pins, place and route only).
- [ ] T24 cocotb bit-exact on hundreds of clips, random and corner-case tests (B)
- [ ] T25 Formal checks on the GRU controller state machine (B)
- [ ] T26 Tier 1 on the PYNQ-Z2 (block RAM in place of SRAM), test-set replay and live demo video (A)

## M5: full-chip sign-off, 2 to 8 Feb

- [ ] T27 Floorplan with SRAM macros, power grid, timing closure, antenna, fill (C)
- [ ] T28 Full-chip DRC/LVS clean, SRAM as black box, documented (C)
- [ ] T29 Post-layout gate-level simulation of a subset matches the golden model (B)
- [ ] T30 Power from switching activity, speech versus silence, energy per decision versus skip rate (A)
- [ ] T31 Optional: DRC against the SG13CMOS5L template (C)
- [ ] T32 Freeze GDS, tag v1.0-rc. Gate G3: else submit Tier 0 with the fallback title

## M6: paper and reproducibility, 9 to 17 Feb

- [ ] T33 `make reproduce` regenerates every figure and table (A)
- [ ] T34 CI badges, container tag and PDK commit pinned (A)
- [ ] T35 README: design, tools, PDK commit, claimed results, manual steps, known gaps (A)
- [ ] T36 Four-page IEEE paper, mentor review around 10 Feb (A)
- [ ] T37 Fresh-clone test on a second machine (B)
- [ ] T38 Submit on EasyChair ("Open-source Design Challenge") by 17 Feb, tag v1.0-submission (A)

## After submission

- [ ] T39 22 Feb to 26 Mar: answer repository-check issues, keep the tag stable, Tier 2 (custom keyword) on a branch
- [ ] T40 9 Apr, if accepted: visa appointment, invitation letter, registration, funds
- [ ] T41 30 Apr: camera-ready, Zenodo DOI for the frozen repository
- [ ] T42 14 to 17 Jun: present in Seville (slides plus PYNQ demo video)

## Before tapeout (from `make project`)

- [x] T43 Replace the template identity on the die. JKU logo IPs removed, `flow/logo/deltawake_logo_mono.png` generated by `flow/logo/make_logo.py`. Template example macros and the Xschem chip views removed too.
- [ ] T44 Ask the chairs whether template files under `Apache-2.0 WITH SHL-2.1` are acceptable next to our Apache-2.0 files

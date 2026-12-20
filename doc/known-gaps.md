# Known gaps

Limitations we know about and state openly in the README and the paper.

- Template-derived files carry `Apache-2.0 WITH SHL-2.1`. Our own sources are Apache-2.0 and our documentation is CC-BY-4.0. Acceptability of the template files is to be confirmed with the challenge chairs (TASKS T44).
- The PDM stimulus in `model/` is a second-order sigma-delta modulator, not a measured microphone. Real microphones use higher-order modulators.
- `macros/dw_frontend/fpga/` still holds the template's iCE40 and ECP5 board files, whose pin maps describe the counter. DeltaWake's FPGA prototype targets the PYNQ-Z2 (TASKS T14), which is not set up yet.
- The 91.5% figure uses the dataset's aligned 1 s clips. With each keyword placed in a 3 s stream of background noise and the chip's trigger and window rules (`model/scripts/eval_stream.py`), keyword accuracy is 83.7% in a quiet room (86.2% with an ideal window, no false wakes from 400 noise streams). At 10 dB SNR it falls to 45% with the energy trigger and 60% with a noise-floor tracker, because the model was trained without added noise (68% even with an ideal window). Noise-augmented training is the fix (TASKS T07).
- In the stream evaluation, 17% of the non-keyword words (the unknown class) end as a wake in a quiet room. `WAKE_CFG` margin and a narrower class mask trade this against keyword recall.
- `dw_frontend` closes timing at 200 ns (5 MHz) while the chip runs at 976.6 ns (1.024 MHz). Power numbers must use the real clock.
- Tier 0 holds the `wake` pin low. The delta-GRU (Tier 1) is not in the chip yet.
- Sign-off uses the three 1.2 V corners (1.08, 1.20, 1.32 V). The chip is not checked for operation at 1.5 V.
- The chip-level Xschem schematic and mixed-signal testbench of the template were removed. LVS of the chip is the Netgen run inside LibreLane against the gate-level netlist.
- The `mic_clk` output is a gated copy of `clk` through a pad, so its duty cycle and delay are set by the pad. It is not timed as a clock output (false path in the SDC).

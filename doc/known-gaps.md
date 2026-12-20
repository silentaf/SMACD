# Known gaps

Limitations we know about and state openly in the README and the paper.

- Template-derived files carry `Apache-2.0 WITH SHL-2.1`. Our own sources are Apache-2.0 and our documentation is CC-BY-4.0. Acceptability of the template files is to be confirmed with the challenge chairs (TASKS T44).
- The PDM stimulus in `model/` is a second-order sigma-delta modulator, not a measured microphone. Real microphones use higher-order modulators.
- `macros/dw_frontend/fpga/` still holds the template's iCE40 and ECP5 board files, whose pin maps describe the counter. DeltaWake's FPGA prototype targets the PYNQ-Z2 (TASKS T14), which is not set up yet.
- Accuracy on continuous audio comes from simulated streams (`model/scripts/eval_stream.py`): Speech Commands words placed in Speech Commands background noise, not recordings made with a PDM microphone. With the chip defaults the keyword accuracy is 88.8% in a quiet room, 87.2% at 20 dB SNR and 79.9% at 10 dB SNR (`model/README.md`).
- Unknown words (not one of the 10 keywords) end as a wake in 23 to 37% of the stream cases. The output layer was trained for 12-class accuracy, not for rejection. `WAKE_CFG` (margin and class mask) trades this against keyword recall, and the trade-off curve is not measured yet.
- The noise floor rises 4 energy units a frame. After a sudden lasting rise of the background (a fan starts), the trigger opens further windows until the floor has caught up, about 100 frames (1.6 s) for a step of 400. These windows cost GRU work but produced no wakes in the noise-only streams.
- `dw_frontend` closes timing at 200 ns (5 MHz) while the chip runs at 976.6 ns (1.024 MHz). Power numbers must use the real clock.
- Tier 0 holds the `wake` pin low. The delta-GRU (Tier 1) is not in the chip yet.
- Sign-off uses the three 1.2 V corners (1.08, 1.20, 1.32 V). The chip is not checked for operation at 1.5 V.
- The chip-level Xschem schematic and mixed-signal testbench of the template were removed. LVS of the chip is the Netgen run inside LibreLane against the gate-level netlist.
- The `mic_clk` output is a gated copy of `clk` through a pad, so its duty cycle and delay are set by the pad. It is not timed as a clock output (false path in the SDC).

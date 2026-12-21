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
- Full-chip KLayout DRC (regular deck, `verification/drc/`) is clean on every rule but three groups, all inside the pad IP of the template and the IHP library. 187 `Pad.fR` markers (recommended minimum exit length of the pad metal, 7 um) sit at the joints of the `sg13g2_ip__bondpad_70x70` cell and the IO cells. 21 `Ant.e` markers (cumulative antenna ratio with diode, 20532 against 20000) sit at the 7 `sg13g2_IOPadIn` cells, one per input pad, with the same ratio on all 7: the metal is the stacked bondpad plus the pad cell's own wiring, the gate is the pad cell's input receiver. The maximal deck adds 4 `Pad.d1R` markers in the bondpad cell and 4 `NW.d` markers at the corners of the standard-cell rows around the `dw_frontend` halo. LibreLane's own antenna, Magic DRC and KLayout DRC of the core report 0.
- In v0.1 the SPI slave loses the word after bit 65535 of a burst, so a single SPI burst carries at most 2047 words. Later versions wrap the bit counter.

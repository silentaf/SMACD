# Known gaps

Limitations we know about and state openly in the README and the paper.

- Template-derived files carry `Apache-2.0 WITH SHL-2.1`. Our own sources are Apache-2.0 and our documentation is CC-BY-4.0. Acceptability of the template files is to be confirmed with the challenge chairs (TASKS T44).
- The die still carries the template logos and author names until TASKS T43 is done.
- The PDM stimulus in `model/` is a second-order sigma-delta modulator, not a measured microphone. Real microphones use higher-order modulators.
- `macros/dw_frontend/fpga/` still holds the template's iCE40 and ECP5 board files, whose pin maps describe the counter. DeltaWake's FPGA prototype targets the PYNQ-Z2 (TASKS T14), which is not set up yet.
- The decision window is designed (energy trigger, 1 s) but its accuracy with real triggers is not measured yet. The 91.5% figure uses the dataset's aligned 1 s clips.
- `dw_frontend` closes timing at 200 ns (5 MHz) while the chip runs at 976.6 ns (1.024 MHz). Power numbers must use the real clock.

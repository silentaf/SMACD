# Upstream contributions

The template's example macros (`counter`, `inverter`) and the JKU logo IPs named below were later removed from this repository. Items 1 and 2 and the regression result were measured on a clean clone of the template at commit `789d094`, which still has them.

Bugs we report or fix in the open-source tools and PDK, with links to the issues and pull requests.

## 1. Magic DRC targets refused by IIC-OSIC-TOOLS 2026.12

- Found: 2026-12-20, first run of `make regression` on template commit `789d094` (still upstream HEAD on that date) in `hpretl/iic-osic-tools:2026.12`.
- Symptom: `make regression` stops after 13 s in `macros/inverter` `magic-drc` with `[ERROR] The -f pattern <*> matches the top cell <inverter_top>: Magic would flatten it away and check an empty cell!`
- Cause: five Makefiles call `sak-drc.sh -d -m -f "*"`. The 2026.12 `sak-drc.sh` refuses a flatten pattern that matches the top cell. Its message says such a run checked an empty cell, so Magic DRC runs in older containers may have passed without checking anything. This needs confirming.
- Local fix: drop `-f "*"` in `Makefile`, `macros/inverter/Makefile`, `ip/sg13g2_ip__bondpad_70x70/Makefile`, `ip/sg13g2_ip__jku/Makefile`, `ip/sg13g2_ip__jku_names/Makefile`. The READMEs still describe `-f "*"`.
- Consequence: with the flag removed, Magic really checks `inverter_top` and reports 4 markers of `NBL.d` (deep N-well spacing to N-well < 2.2 µm), which the report says is about one violation. KLayout DRC of the same cell passed in the same run. Either the example inverter has a real NBL.d violation that the old flow never saw, or the Magic and KLayout decks disagree. DeltaWake does not use this macro.
- Upstream: issue to be filed at iic-jku/ihp-sg13g2-ams-chip-template once the full regression result is known.

## 2. Liberty files gzipped in the IIC-OSIC-TOOLS 2026.12 PDK

- Found: 2026-12-20, same regression run.
- Symptom: `librelane-magicdrc` of `macros/counter` and `librelane-nodrc` of the chip stop at configuration loading: `Path provided for variable 'CELL_LIBS.*_fast_1p32V_m40C[0]' is invalid: .../sg13g2_stdcell_fast_1p32V_m40C.lib does not exist`.
- Cause: the IHP PDK in the 2026.12 container (commit `141fa84`) ships all 103 liberty files of `sg13g2_stdcell`, `sg13g2_io` and `sg13g2_sram` as `.lib.gz`. The template configs name `.lib`.
- Local fix: `pdk_dir::` liberty paths in `flow/librelane/config.yaml` and `macros/counter/flow/librelane/config.yaml` point to `.lib.gz`. LibreLane reads them fine: the counter hardens in 64 s with 0 Magic DRC, 0 LVS, 0 antenna errors and positive setup and hold slack.
- Still open: `macros/counter/Makefile` `generate-xspice` passes the plain `.lib` to `spi2xspice.py`, which opens it with `open()` and fails. DeltaWake does not need XSPICE models.

## T01 regression result on 2026-12-20 (template `789d094`, IIC-OSIC-TOOLS `2026.12`, IHP PDK `141fa84`)

With fixes 1 and 2 applied, every step of `make regression` passes except two:

- `macros/inverter` Magic DRC: `NBL.d`, see item 1 (analog example, not used by DeltaWake)
- `macros/counter` `generate-xspice`: plain `.lib`, see item 2

Counter macro: 1027 instances, 0 Magic DRC, 0 LVS, 0 antenna, setup slack 13.7 ns, hold slack 0.26 ns. Gate-level cocotb 4 of 4 pass.
Full chip (`librelane-nodrc`, 87 s): die 1.6 x 1.6 mm, 42158 instances, 0 routing DRC, 0 LVS, 0 antenna, setup slack 3.3 ns, hold slack 0.10 ns. The final sign-off DRC is skipped by design in this target.

Logs: `regression_2026.12_run1.log`, `_run2.log`, `regression_2026.12.log`, `_counter.log`, `_rest.log` next to the repository (not committed).

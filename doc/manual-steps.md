# Manual steps

Every step of the flow that is not run by a make target is listed here, for the open-defence part of the judging.

- 2026-12-20: repository started from `ihp-sg13g2-ams-chip-template` commit `789d094` (18 Nov 2026) with `make project NAME=deltawake`.
- 2026-12-20: removed `-f "*"` from the five Magic DRC calls so they run in IIC-OSIC-TOOLS 2026.12 (see upstream.md, item 1).
- 2026-12-20: `pdk_dir::` liberty paths changed from `.lib` to `.lib.gz` for the 2026.12 PDK (see upstream.md, item 2).

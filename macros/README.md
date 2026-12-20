# Macros

Every folder here is one hard macro with its own `Makefile` and `README.md`, following the same conventions as the chip top-level (`make help`, `make all`, `make clean`). The chip builds them through `make build-macros` and cleans them through `make clean-all` in the top-level [`Makefile`](../Makefile). The chip flow reads the committed views in `macros/<name>/final/`.

| Macro | Tier | Contents | Flow |
| --- | --- | --- | --- |
| [`dw_frontend/`](dw_frontend/) | 0 | PDM input, CIC decimator, 16-band IIR filterbank, log2 frame energy, SPI slave, register file | Verilator lint, Icarus Verilog and cocotb simulation against the golden model, LibreLane hardening with Magic and KLayout DRC and Netgen LVS, gate-level cocotb |

The template's example macros (`counter`, digital, and `inverter`, analog) were removed once `dw_frontend` replaced them. They are in the git history and in the upstream [ihp-sg13g2-ams-chip-template](https://github.com/iic-jku/ihp-sg13g2-ams-chip-template).


## Directory Structure

```text
📁 macros/
├─ 📁 dw_frontend/            Tier 0 front end, see dw_frontend/README.md
├─ 📁 scripts/
│  └─ rename_gds_cells.py     renames the cells inside a GDS, used by make macro
├─ Makefile
└─ README.md
```


## Start a New Macro

```sh
cd macros
make macro FROM=dw_frontend NAME=dw_gru
```

`make macro` copies every file of `FROM` that git knows about, runs `make clean` in the copy, renames every file, folder and text occurrence of `FROM` (in the spellings `dw_frontend`, `Dw_frontend` and `DW_FRONTEND`), renames the cells inside any GDS in `layout/`, and lists what still carries the old name. Markdown files are left alone on purpose. It refuses to run when `NAME` exists already, and it needs the `ihp-sg13g2` PDK (`sak-pdk ihp-sg13g2`) and the IIC-OSIC-TOOLS container.

What is left to do in the copy:

1. Replace the RTL in `rtl/` and keep the four source lists in step: `MODULES_SYNTH` and `MODULES_SIM` in the `Makefile`, `VERILOG_FILES` in `flow/librelane/config.yaml`, `DUT_SRCS` in `fpga/dut.mk` and `sources` in the cocotb testbench.
2. Update `CLOCK_PORT`, `DIE_AREA` and `PL_TARGET_DENSITY_PCT` in `flow/librelane/config.yaml`, the pin placement in `flow/librelane/pin_order.cfg`, and the constraints in `impl.sdc` and `signoff.sdc`.
3. Rewrite the testbenches in `testbenches/verilog/` and `testbenches/cocotb/`.
4. Rewrite `README.md`.


## Register the Macro at the Chip Top-Level

There is no central macro list. A new macro is added in these places, all relative to the repository root:

1. `Makefile`: a `build-<NAME>` target, its line in `build-macros`, the `regression` steps, and a `clean` line in `clean-all`.
2. `rtl/deltawake_core.sv`: instantiate the macro.
3. `flow/librelane/config.yaml`: a `MACROS` entry with the view paths (`dir::../../macros/<NAME>/final/...`), the liberty files of the three 1.2 V corners, and the instance placement.
4. `flow/librelane/pdn_cfg.tcl`: a `define_pdn_grid -macro` block when the power pins of the macro are not on the layers of the default grid. The SRAM block for Tier 1 is already there, commented out.
5. `testbenches/cocotb/deltawake_top_tb.py`: the `sources` list names the RTL and the gate-level netlist of every macro.
6. The documentation: [doc/floorplan.md](../doc/floorplan.md), [doc/specifications.md](../doc/specifications.md), [doc/pinout.md](../doc/pinout.md) when pins change, and the top-level `README.md`.

`.gitignore` and `REUSE.toml` need no line: their `macros/*/` patterns already cover the build outputs and the files without a license header of every macro. Add the macro to git before running `reuse lint`, because git does not report the ignored paths inside a folder it does not track yet.

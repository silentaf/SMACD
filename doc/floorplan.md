# Chip Floorplan

The physical floorplan of the DeltaWake chip. This is the human-readable companion to the macro `instances` blocks in [config.yaml](../flow/librelane/config.yaml).

Related documents:
- Pinout: [pinout.md](pinout.md)
- Specifications: [specifications.md](specifications.md)


## Die and core geometry

| Parameter | Value |
|---|---|
| `DIE_AREA` | `[0, 0, 2000, 2000]` µm (2.0 mm × 2.0 mm = 4.0 mm², challenge limit 5 mm²) |
| `CORE_AREA` | `[365, 365, 1635, 1635]` µm (1270 µm × 1270 µm = 1.61 mm²) |
| Padframe margin per side | 365 µm (between die edge and core) |
| Pads | 8 per side, 80 µm wide, 80 µm gaps, row ends 80 µm from the corner cells |
| Clock | 1.024 MHz in operation, timing closed at 200 ns (5 MHz) |
| Core supply | 1.2 V (`VDD` / `VSS`) |
| I/O supply | 3.3 V (`IOVDD` / `IOVSS`) |

The 365 µm padframe margin holds the [bondpads](../ip/sg13g2_ip__bondpad_70x70/), the IHP IO cells, corner cells, fillers and the core power ring (TopMetal1 vertical and TopMetal2 horizontal, 15 µm wide, 5 µm spacing, see [config.yaml](../flow/librelane/config.yaml) and [pdn_cfg.tcl](../flow/librelane/pdn_cfg.tcl)).


## Hard macros

| Macro instance | Cell | Size (W × H) | Lower-left (x, y) | Upper-right (x, y) | Orientation |
|---|---|---|---|---|---|
| `i_deltawake_core.i_frontend` | `dw_frontend_top` | 800 × 800 µm | (435, 435) | (1235, 1235) | N |

The core glue (pad assignment and the `mic_clk` clock gate) is placed by the chip flow around the macro.


## Placement (top view)

```text
y=1635 ┌──────────────────────────────────────────────┐
       │                                              │
       │      free: Tier 1 delta-GRU and SRAMs        │
 1235  │ ┌──────────────────────────────┐             │
       │ │                              │             │
       │ │        dw_frontend_top       │    free     │
       │ │        (435,435) to          │             │
       │ │        (1235,1235)           │             │
       │ │                              │             │
  435  │ └──────────────────────────────┘             │
y= 365 └──────────────────────────────────────────────┘
       x=365                           1235         1635
```

The front end sits in the lower left, close to the west pads (clk, rst_n, pdm_data) and the south pads (SPI). The upper strip (about 1270 × 330 µm) and the right strip (about 330 × 800 µm) are kept free for Tier 1. Tier 1 needs two `RM_IHPSG13_1P_2048x32_c2_bm_bist` (416.64 × 626.7 µm each) and one `RM_IHPSG13_1P_256x32` (416.64 × 118.78 µm). These do not fit in the current free strips, so Tier 1 reshapes the front end macro (it uses about 0.3 mm² of cells) or moves to the 2.2 mm fallback die. See [deltawake_architecture.md](deltawake_architecture.md).


## Constraints when editing the floorplan

For every macro placed at `(X, Y)` with size `W × H`:

1. Inside the core: `X ≥ 365`, `Y ≥ 365`, `X + W ≤ 1635`, `Y + H ≤ 1635`.
2. No overlap with any other macro (global placement diverges with `[GPL-0305]` otherwise).
3. Clear of the IO ring: routing inside the bondpad area is reserved for the padframe.
4. Mirror any change here and in [specifications.md](specifications.md).

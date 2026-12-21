# Chip Floorplan

The physical floorplan of the DeltaWake chip. This is the human-readable companion to the macro `instances` blocks in [config.yaml](../flow/librelane/config.yaml).

Related documents:
- Pinout: [pinout.md](pinout.md)
- Specifications: [specifications.md](specifications.md)


## Die and core geometry

| Parameter | Value |
|---|---|
| `DIE_AREA` | `[0, 0, 2200, 2200]` µm (2.2 mm × 2.2 mm = 4.84 mm², challenge limit 5 mm²) |
| `CORE_AREA` | `[365, 365, 1835, 1835]` µm (1470 µm × 1470 µm = 2.16 mm²) |
| Padframe margin per side | 365 µm (between die edge and core) |
| Pads | 8 per side, 80 µm wide, 102 µm gaps, row ends 103 µm from the corner cells |
| Clock | 1.024 MHz in operation, timing closed at 200 ns (5 MHz) |
| Core supply | 1.2 V (`VDD` / `VSS`) |
| I/O supply | 3.3 V (`IOVDD` / `IOVSS`) |

The 365 µm padframe margin holds the [bondpads](../ip/sg13g2_ip__bondpad_70x70/), the IHP IO cells, corner cells, fillers and the core power ring (TopMetal1 vertical and TopMetal2 horizontal, 15 µm wide, 5 µm spacing, see [config.yaml](../flow/librelane/config.yaml) and [pdn_cfg.tcl](../flow/librelane/pdn_cfg.tcl)).

Tier 0 (tag `v0.1`) used a 2.0 mm × 2.0 mm die with core `[365, 365, 1635, 1635]` and only the front end macro. Tier 1 moved to 2.2 mm because the two 2048 × 32 SRAMs do not fit next to the front end on the smaller core.


## Hard macros

| Macro instance | Cell | Size (W × H) | Lower-left (x, y) | Upper-right (x, y) | Orientation | Pins |
|---|---|---|---|---|---|---|
| `i_deltawake_core.i_frontend` | `dw_frontend_top` | 800 × 800 µm | (435, 435) | (1235, 1235) | N | SPI, debug south, clock and PDM west, GRU bus east |
| `i_deltawake_core.i_gru.i_sram_b` | `RM_IHPSG13_1P_2048x32_c2_bm_bist` | 416.64 × 626.70 µm | (1348, 435) | (1764.64, 1061.70) | FS | top edge |
| `i_deltawake_core.i_gru.i_sram_a` | `RM_IHPSG13_1P_2048x32_c2_bm_bist` | 416.64 × 626.70 µm | (1348, 1138) | (1764.64, 1764.70) | N | bottom edge |
| `i_deltawake_core.i_gru.i_sram_c` | `RM_IHPSG13_1P_256x32_c2_bm_bist` | 416.64 × 118.78 µm | (435, 1255) | (851.64, 1373.78) | FS | top edge |
| `i_deltawake_core.i_gru.i_sram_m` | `RM_IHPSG13_1P_64x64_c2_bm_bist` | 784.48 × 64.36 µm | (435, 1700) | (1219.48, 1764.36) | N | bottom edge |

SRAM A and B hold the GRU weights, SRAM C the gate biases, the output layer and the decision ring buffer, and SRAM M the int16 accumulated gate pre-activations of the delta-GRU (memory plan in [deltawake_architecture.md](deltawake_architecture.md)). All SRAM pins sit on one edge. A and B face each other across a 76 µm channel, C and M face the open area between them. Every SRAM is at orientation N or FS, so one Metal5 stripe grid (`sram_NS` in [pdn_cfg.tcl](../flow/librelane/pdn_cfg.tcl)) feeds their Metal4 supply pins, and `PDN_MACRO_CONNECTIONS` ties both of their supply pairs (`VDD!`/`VSS!` and `VDDARRAY!`/`VSS!`) to `VDD`/`VSS`.

The GRU logic (`dw_gru_core`, `dw_gru_top`) is synthesized flat with the core glue and placed in the free area, about 0.43 mm² of cells in 0.78 mm².


## Placement (top view)

```text
y=1835 ┌────────────────────────────────────────────────────────┐
  1764 │ ┌──────────── SRAM M (N) ─────────┐   ┌──────────────┐ │
  1700 │ └─────────────── pins ────────────┘   │              │ │
       │                                       │  SRAM A (N)  │ │
       │          GRU logic                    │              │ │
  1374 │ ┌─ pins ─────────────┐                │              │ │
  1255 │ └─ SRAM C (FS) ──────┘                └──── pins ────┘ │  1138
  1235 │ ┌─────────────────────────────┐  GRU     channel        │
       │ │                             │  logic ┌──── pins ────┐ │  1062
       │ │       dw_frontend_top       │  strip │              │ │
       │ │                             │ <-GRU  │  SRAM B (FS) │ │
       │ │                             │   bus  │              │ │
   435 │ └─────────────────────────────┘        └──────────────┘ │
y= 365 └────────────────────────────────────────────────────────┘
       x=365  435                    1235    1348         1765  1835
```

The front end sits in the lower left, close to the west pads (clk, rst_n, pdm_data) and the south pads (SPI). Its GRU bus pins face the logic strip between it and SRAM B.


## Constraints when editing the floorplan

For every macro placed at `(X, Y)` with size `W × H`:

1. Inside the core: `X ≥ 365`, `Y ≥ 365`, `X + W ≤ 1835`, `Y + H ≤ 1835`.
2. No overlap with any other macro (global placement diverges with `[GPL-0305]` otherwise).
3. Clear of the IO ring: routing inside the bondpad area is reserved for the padframe.
4. Mirror any change here and in [specifications.md](specifications.md).

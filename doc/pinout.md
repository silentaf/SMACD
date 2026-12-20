# Chip Pinout

Every bondpad of the DeltaWake chip, the `deltawake_top` port it is attached to, and its role inside the core. The padframe has **8 pads per side, 32 bondpads in total**, bonded one-to-one into a QFN-32.

Order convention, the same as the four `PAD_*` lists in [config.yaml](../flow/librelane/config.yaml):
- `PAD_WEST` / `PAD_EAST`: bottom to top
- `PAD_NORTH` / `PAD_SOUTH`: left to right

Related documents:
- Floorplan: [floorplan.md](floorplan.md)
- Specifications: [specifications.md](specifications.md)
- Architecture and register map: [deltawake_architecture.md](deltawake_architecture.md)
- Bond plan: [packaging/config.yaml](../packaging/config.yaml) (`PINOUT`)


## Top-level ports

Defined in [deltawake_top.sv](../rtl/deltawake_top.sv):

| Top-level port | Direction | Width | Role |
|---|---|---|---|
| `clk_PAD` | in | 1 | 1.024 MHz system clock, also the microphone clock source |
| `rst_n_PAD` | in | 1 | active-low reset, asynchronous assert, synchronous release |
| `input_PAD` | in | 5 | digital inputs, see below |
| `output_PAD` | out | 13 | digital outputs (4 mA pad drivers), see below |
| `VDD`, `VSS` | supply | 3 pads each | 1.2 V core |
| `IOVDD`, `IOVSS` | supply | 3 pads each | 3.3 V I/O |

Bit assignment, set in [deltawake_core.sv](../rtl/deltawake_core.sv):

| Port bit | Signal | Notes |
|---|---|---|
| `input_PAD[0]` | `pdm_data` | microphone data, sampled on the rising edge of `clk` |
| `input_PAD[1]` | `test_mode` | 0 = microphone, 1 = PCM samples written over SPI |
| `input_PAD[2]` | `spi_sck` | SPI mode 0, at most `clk`/8 |
| `input_PAD[3]` | `spi_cs_n` | |
| `input_PAD[4]` | `spi_mosi` | |
| `output_PAD[0]` | `mic_clk` | gated copy of `clk` (latch-based clock gate), off after reset, on with `CTRL[3]` |
| `output_PAD[1]` | `spi_miso` | |
| `output_PAD[2]` | `wake` | keyword detected (Tier 1), held low in Tier 0 |
| `output_PAD[3]` | `irq` | level, any enabled interrupt |
| `output_PAD[4]` | `frame` | one-cycle pulse per 16 ms frame |
| `output_PAD[12:5]` | `dbg[7:0]` | debug bus selected by `DBG_SEL`, 0 after reset |


## Pad table

| QFN pin | Side | Pad instance | Port | Signal |
|---|---|---|---|---|
| 1 | West | `clk_pad` | `clk_PAD` | clk |
| 2 | West | `rst_n_pad` | `rst_n_PAD` | rst_n |
| 3 | West | `g_inputs[0].input_pad` | `input_PAD[0]` | pdm_data |
| 4 | West | `g_iovdd_pads[0].iovdd_pad` | `IOVDD` | I/O supply |
| 5 | West | `g_iovss_pads[0].iovss_pad` | `IOVSS` | I/O ground |
| 6 | West | `g_vdd_pads[0].vdd_pad` | `VDD` | core supply |
| 7 | West | `g_vss_pads[0].vss_pad` | `VSS` | core ground |
| 8 | West | `g_outputs[0].output_pad` | `output_PAD[0]` | mic_clk |
| 9 | South | `g_inputs[2].input_pad` | `input_PAD[2]` | spi_sck |
| 10 | South | `g_inputs[3].input_pad` | `input_PAD[3]` | spi_cs_n |
| 11 | South | `g_inputs[4].input_pad` | `input_PAD[4]` | spi_mosi |
| 12 | South | `g_outputs[1].output_pad` | `output_PAD[1]` | spi_miso |
| 13 | South | `g_outputs[2].output_pad` | `output_PAD[2]` | wake |
| 14 | South | `g_outputs[3].output_pad` | `output_PAD[3]` | irq |
| 15 | South | `g_outputs[4].output_pad` | `output_PAD[4]` | frame |
| 16 | South | `g_inputs[1].input_pad` | `input_PAD[1]` | test_mode |
| 17 | East | `g_vdd_pads[1].vdd_pad` | `VDD` | core supply |
| 18 | East | `g_vss_pads[1].vss_pad` | `VSS` | core ground |
| 19 | East | `g_iovdd_pads[1].iovdd_pad` | `IOVDD` | I/O supply |
| 20 | East | `g_iovss_pads[1].iovss_pad` | `IOVSS` | I/O ground |
| 21 | East | `g_outputs[5].output_pad` | `output_PAD[5]` | dbg[0] |
| 22 | East | `g_outputs[6].output_pad` | `output_PAD[6]` | dbg[1] |
| 23 | East | `g_outputs[7].output_pad` | `output_PAD[7]` | dbg[2] |
| 24 | East | `g_outputs[8].output_pad` | `output_PAD[8]` | dbg[3] |
| 25 | North | `g_outputs[9].output_pad` | `output_PAD[9]` | dbg[4] |
| 26 | North | `g_outputs[10].output_pad` | `output_PAD[10]` | dbg[5] |
| 27 | North | `g_outputs[11].output_pad` | `output_PAD[11]` | dbg[6] |
| 28 | North | `g_outputs[12].output_pad` | `output_PAD[12]` | dbg[7] |
| 29 | North | `g_vdd_pads[2].vdd_pad` | `VDD` | core supply |
| 30 | North | `g_vss_pads[2].vss_pad` | `VSS` | core ground |
| 31 | North | `g_iovdd_pads[2].iovdd_pad` | `IOVDD` | I/O supply |
| 32 | North | `g_iovss_pads[2].iovss_pad` | `IOVSS` | I/O ground |

QFN pins run counter-clockwise from pin 1 at the top of the west side. On the die this means the west list is pins 8 to 1 (bottom to top), the south list pins 9 to 16, the east list pins 17 to 24, and the north list pins 32 to 25 (left to right).

The three supply sets sit on the west, east and north sides, so each side of the core ring is fed from a nearby pad pair. The audio-related pins (clk, pdm_data, mic_clk) are grouped on the west side next to one supply set, and are listed as guarded wires in the bond plan.

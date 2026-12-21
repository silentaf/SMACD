# DeltaWake architecture (interfaces frozen 2026-12-20, T08)

DeltaWake is an always-on keyword-spotting chip in IHP SG13G2. A PDM MEMS microphone connects directly to it, and a wake pin rises when one of the trained keywords is heard. The bit-exact reference for every block is the Python golden model in [`model/dwmodel`](../model/dwmodel). The numbers below come from [`model/dwmodel/spec.py`](../model/dwmodel/spec.py). Change them there first.

## Signal chain

1. PDM input at 1.024 MHz. The clock comes from an external oscillator shared with the microphone. The chip does not drive the microphone clock, because a 3.3 V pad toggling at 1 MHz into about 10 pF costs about 100 µW.
2. CIC decimator, order 4, ratio 64, 25-bit registers. Output 16 kHz.
3. PCM conversion: offset removal, programmable gain shift 0 to 8, saturation to 16 bits.
4. Filterbank: 16 band-pass biquads, direct form I, shared numerator `x[n] - x[n-2]`, Q2.14 coefficients written over SPI, 24-bit state with 6 guard bits. Truncation with first-order error feedback (a 14-bit residual per channel) removes the rounding offset that the 100 Hz channel would otherwise amplify about 650 times. Default centres are mel spaced from 100 Hz to 6 kHz. One shared multiplier: 3 products per channel, 48 of the 64 clock cycles per sample.
5. Frame energy: sum of `|y|` over 256 samples (16 ms, 62.5 frames per second), 32-bit accumulator.
6. Log compression: leading-one log2 with 3 mantissa bits, 8-bit feature (Q5.3).
7. Tier 1: delta-GRU classifier, 16 inputs, 64 hidden units, 12 classes, 8-bit weights in IHP SRAM macros (two 2048x32, one 256x32, one 64x64 for the pre-activation memory), loaded over SPI. Only inputs and hidden states that changed by more than a threshold trigger work. Weights are stored column-wise so that a skipped input also skips its SRAM reads.
8. Wake logic: argmax with a programmable confidence threshold drives the wake pin and an interrupt.

## Delta-GRU number formats (from the T07 sweep, 2026-12-20)

- Input: feature minus a per-channel integer offset, used as Q2.5 (a shift of 5, lossless)
- Weights and biases: 8-bit Q1.6. Hidden state: 8-bit Q0.7. Pre-activation memories M_r, M_z, M_nx, M_nh: 16-bit Q5.10
- Activations: hard-sigmoid `clamp(x/4 + 1/2, 0, 1)` and hard-tanh `clamp(x, -1, 1)`
- Delta threshold 0.1 for inputs and hidden state: 91.8% test accuracy (12 classes) in fake quantization with 25% of the dense multiply-accumulates, against 92.5% for the floating-point GRU. The bit-exact integer model after noise training (v3) reaches 92.0% with 24%, results in `model/README.md`
- Per frame at 25% density: about 3.8k GRU plus 0.8k output-layer multiply-accumulates in 16 ms (16384 clock cycles at 1.024 MHz), so one 8x8 multiplier is enough with 4 MACs per 32-bit SRAM word

## Clocking

One clock domain at 1.024 MHz for the whole chip. Blocks that are idle are clock gated.

## Memory plan (T08)

| Content | Bytes | Storage |
|---|---|---|
| Input weights W_x (3 x 64 x 16) | 3072 | SRAM A, 2048x32 |
| Recurrent weights W_h (3 x 64 x 64) | 12288 | SRAM A (5120 B) and SRAM B, 2048x32 |
| Gate biases (2 x 192) and output layer (12 x 64 + 12) | 1164 | SRAM B (rest) and SRAM C, 256x32 |
| Total | 16524 | 17408 available |

- SRAM A and B: `RM_IHPSG13_1P_2048x32_c2_bm_bist`, 416.64 x 626.70 µm each. SRAM C: `RM_IHPSG13_1P_256x32_c2_bm_bist`, 416.64 x 118.78 µm. SRAM M (the four int16 pre-activation memories of each hidden unit in one 64-bit word): `RM_IHPSG13_1P_64x64_c2_bm_bist`, 784.48 x 64.36 µm. Together 0.62 mm².
- Weights are stored column by column: one input j or hidden unit k owns 192 consecutive bytes (48 words, all three gates), so a skipped delta skips 48 SRAM reads. Each 32-bit word feeds 4 multiply-accumulates.
- The 4 x 64 pre-activation memories (4096 bits) are an option for `RM_IHPSG13_1P_64x64_c2_bm_bist` (784.48 x 64.36 µm) in place of 4096 flip-flops. Decide in M4 after a first synthesis.
- Die: about 2.0 x 2.0 mm (4.0 mm², core about 1.27 x 1.27 mm with the template's 365 µm pad margin), fallback 2.2 x 2.2 mm (4.84 mm²). The 5 mm² limit includes the pad frame.

## Pins (T08, QFN-32)

| Pin | Signal | Dir | Notes |
|---|---|---|---|
| 1 | `clk` | in | 1.024 MHz, from the same oscillator as the microphone clock |
| 2 | `rst_n` | in | active low, asynchronous assert, synchronous release |
| 3 | `pdm_data` | in | microphone data, sampled on the rising edge of `clk` |
| 4, 5 | IOVDD, IOVSS | supply | 3.3 V I/O |
| 6, 7 | VDD, VSS | supply | 1.2 V core |
| 8 | `mic_clk` | out | optional copy of `clk` for the microphone, off after reset (costs about 100 µW when on) |
| 9 | `spi_sck` | in | SPI mode 0, at most `clk`/8 (128 kHz) |
| 10 | `spi_cs_n` | in | |
| 11 | `spi_mosi` | in | |
| 12 | `spi_miso` | out | high impedance is not needed (single device), driven low when idle |
| 13 | `wake` | out | high while the wake interrupt is pending, cleared by writing 1 to `IRQ[17]` (Tier 1, held low in Tier 0) |
| 14 | `irq` | out | level, any enabled interrupt |
| 15 | `frame` | out | one-cycle pulse per 16 ms frame (debug, measures the frame rate) |
| 16 | `test_mode` | in | 0 = microphone input, 1 = PCM samples written over SPI (bypasses PDM and CIC) |
| 17 to 20 | VDD, VSS, IOVDD, IOVSS | supply | second supply set |
| 21 to 28 | `dbg[7:0]` | out | debug bus selected by `DBG_SEL` (features, PCM, state), 0 after reset |
| 29 to 32 | VDD, VSS, IOVDD, IOVSS | supply | third supply set |

Pad positions, pad instances and die sides are in [pinout.md](pinout.md). All outputs use the 4 mA pad driver.

## SPI protocol (T08)

All registers and memories are 32-bit words addressed by a 16-bit word address. The SPI slave oversamples `spi_sck` with `clk`, so there is one clock domain. A transaction is one command byte, two address bytes (MSB first), then data words, MSB first, with the address incrementing after every word.

- `0x02` write: data words follow on MOSI
- `0x03` read: 8 dummy clocks, then data words on MISO
- Weight loading: 4352 words take about 1.1 s at 128 kHz, done once after power-up

## Register map (T08, word addresses)

| Address | Name | Access | Content |
|---|---|---|---|
| 0x0000 | `ID` | R | 0x44570001 ("DW", version 1) |
| 0x0001 | `CTRL` | RW | [0] front end on, [1] GRU on, [2] soft reset, [3] `mic_clk` on, [7:4] PCM gain 0 to 8, [8] reserved (stored, no function: the GRU is reset at the start of every decision window) |
| 0x0002 | `STATUS` | R | [15:0] frame counter, [17:16] copy of `IRQ` pending (new features, wake), [18] GRU busy. Flags clear only through `IRQ`, so burst reads have no side effects |
| 0x0003 | `IRQ` | RW | [1:0] enable (new features, wake), [17:16] pending, write 1 to clear |
| 0x0004 | `WAKE_CFG` | RW | [11:0] target class mask, [31:16] minimum logit margin over the next class (Q.13) |
| 0x0005 | `DELTA_TH` | RW | [7:0] input threshold TX (reset 3), [15:8] hidden threshold TH (reset 12) |
| 0x0006 | `WINDOW` | RW | [7:0] frames per decision window (reset 62), [11:8] frames kept from before the trigger, at most 6 (reset 6) |
| 0x0009 | `VAD_CFG` | RW | [15:0] trigger level for the frame energy e (sum of the 16 features minus the `OFFSET` sum), [19:16] frames above level to trigger, [20] 1: level relative to the tracked noise floor, 0: absolute, [23:21] floor rise per frame. Reset: level 200, 2 frames, floor mode, rise 4 (from `model/scripts/eval_stream.py`) |
| 0x0007 | `DBG_SEL` | RW | [3:0] debug bus source |
| 0x0008 | `PCM_IN` | W | [15:0] one PCM sample in test mode |
| 0x0010 to 0x002F | `COEF[c]` | RW | 2 words per channel: {a1, b}, {0, a2}, Q2.14 |
| 0x0030 to 0x0033 | `OFFSET` | RW | 16 feature offsets, 4 per word (byte 0 = channel 4w) |
| 0x0040 to 0x0043 | `FEAT` | R | latest 16 features, 4 per word |
| 0x0050 to 0x0055 | `SCORE` | R | 12 logits, 2 per word, int16 after saturation |
| 0x0056 | `RESULT` | R | [3:0] best class, [31:16] margin over the next class |
| 0x0057 | `DELTA_CNT` | R | [15:0] input deltas, [31:16] hidden deltas sent in the last window |
| 0x1000 to 0x17FF | SRAM A | RW | weights, see memory plan |
| 0x1800 to 0x1FFF | SRAM B | RW | weights |
| 0x2000 to 0x20FF | SRAM C | RW | biases and output layer |

SRAM M (64x64, pre-activation memories) is internal and not on the SPI bus. The `wake` pin (`output_PAD[2]`) is `IRQ` pending bit 1: it rises at a decision that passes `WAKE_CFG` and stays high until the host writes 1 to `IRQ[17]`.

Reset values of `COEF` and `OFFSET` are the defaults of the golden model, so the front end works without any SPI write.

Decision window: the front end runs all the time and keeps the last 8 frames in a 128-byte ring buffer. The GRU is off in silence. When the summed log energy stays above `VAD_CFG` for the set number of frames (by default measured from a noise floor that drops at once to a quieter frame and rises 4 units a frame), the GRU is reset, fed the `WINDOW[11:8]` buffered frames, then the live frames, up to `WINDOW[7:0]` frames in total (about 1 s). It decides once at the end and goes back to sleep. Each frame is processed once, so the cycle budget per frame is the same as for a free-running GRU, and silence costs no GRU work at all. This matches the training setup (1 s clips with time-shift augmentation). Measured on continuous audio in `doc/known-gaps.md`.

## Targets

- About 90% on Google Speech Commands, 12 classes, measured with the bit-exact model
- Tens of µW at 1.2 V, from gate-level power analysis (to be replaced by the measured number)
- About 1 mm² of core inside the 5 mm² die limit

## Scope tiers

- Tier 0 (valid entry): PDM to features over SPI, inside the pad ring, DRC/LVS clean
- Tier 1 (target): delta-GRU, SRAM weights, wake pin
- Tier 2 (stretch): on-chip enrolment of a custom keyword from 3 to 5 examples

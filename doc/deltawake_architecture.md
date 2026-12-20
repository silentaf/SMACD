# DeltaWake architecture (draft, frozen by 3 Jan 2027)

DeltaWake is an always-on keyword-spotting chip in IHP SG13G2. A PDM MEMS microphone connects directly to it, and a wake pin rises when one of the trained keywords is heard. The bit-exact reference for every block is the Python golden model in [`model/dwmodel`](../model/dwmodel). The numbers below come from [`model/dwmodel/spec.py`](../model/dwmodel/spec.py). Change them there first.

## Signal chain

1. PDM input at 1.024 MHz. The clock comes from an external oscillator shared with the microphone. The chip does not drive the microphone clock, because a 3.3 V pad toggling at 1 MHz into about 10 pF costs about 100 µW.
2. CIC decimator, order 4, ratio 64, 25-bit registers. Output 16 kHz.
3. PCM conversion: offset removal, programmable gain shift 0 to 8, saturation to 16 bits.
4. Filterbank: 16 band-pass biquads, direct form I, shared numerator `x[n] - x[n-2]`, Q2.14 coefficients written over SPI, 24-bit state with 6 guard bits. Truncation with first-order error feedback (a 14-bit residual per channel) removes the rounding offset that the 100 Hz channel would otherwise amplify about 650 times. Default centres are mel spaced from 100 Hz to 6 kHz. One shared multiplier: 3 products per channel, 48 of the 64 clock cycles per sample.
5. Frame energy: sum of `|y|` over 256 samples (16 ms, 62.5 frames per second), 32-bit accumulator.
6. Log compression: leading-one log2 with 3 mantissa bits, 8-bit feature (Q5.3).
7. Tier 1: delta-GRU classifier, 16 inputs, 64 hidden units, 12 classes, 8-bit weights in IHP SRAM macros (up to four `RM_IHPSG13_1P_1024x32`), loaded over SPI. Only inputs and hidden states that changed by more than a threshold trigger work. Weights are stored column-wise so that a skipped input also skips its SRAM reads.
8. Wake logic: argmax with a programmable confidence threshold drives the wake pin and an interrupt.

## Delta-GRU number formats (from the T07 sweep, 2026-12-20)

- Input: feature minus a per-channel integer offset, used as Q2.5 (a shift of 5, lossless)
- Weights and biases: 8-bit Q1.6. Hidden state: 8-bit Q0.7. Pre-activation memories M_r, M_z, M_nx, M_nh: 16-bit Q5.10
- Activations: hard-sigmoid `clamp(x/4 + 1/2, 0, 1)` and hard-tanh `clamp(x, -1, 1)`
- Delta threshold 0.1 for inputs and hidden state: 91.8% test accuracy (12 classes) with 25% of the dense multiply-accumulates, against 92.5% for the floating-point GRU
- Per frame at 25% density: about 3.8k GRU plus 0.8k output-layer multiply-accumulates in 16 ms (16384 clock cycles at 1.024 MHz), so one 8x8 multiplier is enough with 4 MACs per 32-bit SRAM word

## Clocking

One clock domain at 1.024 MHz for the whole chip. Blocks that are idle are clock gated.

## Interfaces (planned, about 20 pads)

- `clk` (1.024 MHz in), `rst_n`, `pdm_data` (in)
- SPI slave: `sck`, `cs_n`, `mosi`, `miso`
- `wake` (out), `irq` (out), optional debug outputs
- Supplies: VDD (core 1.2 V), VSS, IOVDD (3.3 V), IOVSS

## Register map

To be written in T08. It covers filter coefficients, gain, GRU input offsets, delta thresholds, weight memory window, feature readout, class scores and status.

## Targets

- About 90% on Google Speech Commands, 12 classes, measured with the bit-exact model
- Tens of µW at 1.2 V, from gate-level power analysis (to be replaced by the measured number)
- About 1 mm² of core inside the 5 mm² die limit

## Scope tiers

- Tier 0 (valid entry): PDM to features over SPI, inside the pad ring, DRC/LVS clean
- Tier 1 (target): delta-GRU, SRAM weights, wake pin
- Tier 2 (stretch): on-chip enrolment of a custom keyword from 3 to 5 examples

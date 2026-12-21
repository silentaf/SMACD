# dw_gru: Tier 1 delta-GRU

The keyword classifier of DeltaWake: a delta-GRU with 16 inputs, 64 hidden units and 12 classes, with 8-bit weights in SRAM. It is bit-exact with the integer model [`model/dwmodel/gru_int.py`](../../model/dwmodel/gru_int.py).

Status (2026-12-21): the engine `rtl/dw_gru_core.sv` and the wrapper `rtl/dw_gru_top.sv` (SRAM macros, GRU registers, ring buffer, energy trigger, decision window) are written and verified in simulation. They are not hardened as a macro: the chip flow synthesizes them flat with the core glue and places the four SRAM macros itself (`flow/librelane/config.yaml`, [doc/floorplan.md](../../doc/floorplan.md)). `flow/librelane/` and `fpga/` in this folder are still the copies made by `make macro` and are not used.

## Engine

`dw_gru_core` takes three commands: utterance reset (memories from the biases), one frame step, and decide (output layer, argmax, margin over the next class). Per step it scans the 80 weight columns (16 inputs, 64 hidden units) once for each of the 48 words of a column. Only a column whose delta passes the threshold reads its 32-bit word and does 4 multiply-accumulates, so the work and the SRAM reads follow the temporal sparsity. The four pre-activation memories of a unit share one 64-bit word, for an `RM_IHPSG13_1P_64x64_c2_bm_bist` macro. Weights use the layout in [`model/dwmodel/weights_image.py`](../../model/dwmodel/weights_image.py).

| Quantity | Value |
|---|---|
| Cycles per frame step | 4400 (27 % of the 16384-cycle frame at 1.024 MHz), independent of sparsity |
| Weight reads per frame, trained model, test clips | 25 % of dense |
| Area after synthesis (Yosys, typical corner, memories excluded) | 0.26 mm², 18.0k cells, 1986 flip-flops |

## Wrapper

`dw_gru_top` adds the memories and the control around the engine:

| Part | Implementation |
|---|---|
| Weights | SRAM A and B, `RM_IHPSG13_1P_2048x32_c2_bm_bist` each (bus 0x1000 and 0x1800) |
| Output layer, ring buffer | SRAM C, `RM_IHPSG13_1P_256x32_c2_bm_bist` (bus 0x2000): output layer at words 0 to 194, 8 frames of features at words 200 to 231 |
| Pre-activation memories | SRAM M, `RM_IHPSG13_1P_64x64_c2_bm_bist`, engine only |
| Registers | `WAKE_CFG`, `DELTA_TH`, `WINDOW`, `VAD_CFG`, `OFFSET`, `SCORE`, `RESULT`, `DELTA_CNT` (map in `doc/deltawake_architecture.md`) |

Decision window: every frame goes into the ring buffer. After `VAD_CFG[19:16]` consecutive frames whose energy (sum of feature minus offset) is more than `VAD_CFG[15:0]` above a tracked noise floor (or above zero in absolute mode, `VAD_CFG[20]` = 0), the engine is reset and fed up to 6 frames from before the trigger, then the live frames, `WINDOW[7:0]` frames in total. It then decides once, and `wake_o` pulses when the best class is in the `WAKE_CFG` mask with at least the set margin. The bus reaches the SRAMs only while the GRU is off. Reset defaults (floor mode, level 200, 2 frames, floor rise 4 a frame, 6 pre-trigger frames) come from the stream evaluation in `model/scripts/eval_stream.py`.

## Verification

`testbenches/cocotb/unit/test_dw_gru_core.py` runs the engine with behavioural memories (one cycle of read latency, bit-mask writes, like the IHP macros) against `IntGru` and checks the hidden state after every frame, the 12 scores, the decision and the delta counts:

- trained model (`runs/deltagru_v3/theta_0.1.pt`) on test-set clips from `testbenches/vectors/gru_trained.npz` (24 clips, two per class, made by `model/scripts/gen_gru_vectors.py`)
- large random weights with zero thresholds, so the memories saturate
- deltas exactly at the threshold, and tied logits

```sh
../../scripts/in_container.sh make lint-verilog-all
../../scripts/in_container.sh make sim-rtl-cocotb          # 6 clips, GRU_CLIPS=24 for all
```

`testbenches/cocotb/unit/test_dw_gru_top.py` runs `dw_gru_top` with the IHP SRAM behavioural models (`FUNCTIONAL`): register and SRAM access over the bus, then a full window on a stream of background, a test clip and background, once with the absolute trigger and once with the reset values (noise-floor trigger). The trigger frame, the pre-trigger frames, the scores, the decision, the delta counts and the wake pulse must match `IntGru` and a Python copy of the window rules.

```sh
cd testbenches/cocotb/unit && ../../../../../scripts/in_container.sh python3 test_dw_gru_top.py
```

# dw_gru: Tier 1 delta-GRU

The keyword classifier of DeltaWake: a delta-GRU with 16 inputs, 64 hidden units and 12 classes, with 8-bit weights in SRAM. It is bit-exact with the integer model [`model/dwmodel/gru_int.py`](../../model/dwmodel/gru_int.py).

Status (2026-12-21): the engine `rtl/dw_gru_core.sv` is written and verified in simulation. The wrapper with the SRAM macros, the register interface and the decision-window controller are not written yet, and the macro is not hardened. `flow/librelane/` and `fpga/` are still the copies made by `make macro` and are not usable yet.

## Engine

`dw_gru_core` takes three commands: utterance reset (memories from the biases), one frame step, and decide (output layer, argmax, margin over the next class). Per step it scans the 80 weight columns (16 inputs, 64 hidden units) once for each of the 48 words of a column. Only a column whose delta passes the threshold reads its 32-bit word and does 4 multiply-accumulates, so the work and the SRAM reads follow the temporal sparsity. The four pre-activation memories of a unit share one 64-bit word, for an `RM_IHPSG13_1P_64x64_c2_bm_bist` macro. Weights use the layout in [`model/dwmodel/weights_image.py`](../../model/dwmodel/weights_image.py).

| Quantity | Value |
|---|---|
| Cycles per frame step | 4400 (27 % of the 16384-cycle frame at 1.024 MHz), independent of sparsity |
| Weight reads per frame, trained model, test clips | 25 % of dense |
| Area after synthesis (Yosys, typical corner, memories excluded) | 0.26 mm², 18.0k cells, 1986 flip-flops |

## Verification

`testbenches/cocotb/unit/test_dw_gru_core.py` runs the engine with behavioural memories (one cycle of read latency, bit-mask writes, like the IHP macros) against `IntGru` and checks the hidden state after every frame, the 12 scores, the decision and the delta counts:

- trained model (`runs/deltagru_v2/theta_0.1.pt`) on test-set clips from `testbenches/vectors/gru_trained.npz` (24 clips, two per class, made by `model/scripts/gen_gru_vectors.py`)
- large random weights with zero thresholds, so the memories saturate
- deltas exactly at the threshold, and tied logits

```sh
../../scripts/in_container.sh make lint-verilog-all
../../scripts/in_container.sh make sim-rtl-cocotb          # 6 clips, GRU_CLIPS=24 for all
```

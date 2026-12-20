# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Bit-exact test of dw_gru_core against the integer delta-GRU (model/dwmodel/gru_int.py).
# Checks the hidden state after every frame, the 12 scores, the decision and the delta counts.
# Run inside the container: python3 test_dw_gru_core.py

import os
import sys
from pathlib import Path

import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge, ReadOnly
from cocotb_tools.runner import get_runner

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path.insert(0, str(REPO / "model"))

from dwmodel.gru_int import IntGru, decide  # noqa: E402
from dwmodel.weights_image import pack_image  # noqa: E402

VECTORS = HERE.parent.parent / "vectors" / "gru_trained.npz"
CMD_RESET, CMD_STEP, CMD_DECIDE = 0, 1, 2
MAX_CYCLES = 16384            # one 16 ms frame at 1.024 MHz


def load_trained():
    v = np.load(VECTORS)
    m = IntGru(v["w_ih"], v["w_hh"], v["b_ih"], v["b_hh"], v["w_fc"], v["b_fc"], v["offset"],
               int(v["tx"]), int(v["th"]))
    return m, v["features"], v["labels"]


def random_model(rng, scale):
    """Large random weights, so the memories saturate and the activations clamp."""
    def w(shape):
        return np.clip(np.rint(rng.normal(0, scale, shape)), -128, 127).astype(np.int64)
    return IntGru(w((192, 16)), w((192, 64)), w(192), w(192), w((12, 64)), w(12),
                  rng.integers(0, 60, 16), tx=0, th=0)


def signed(v, bits):
    v = int(v)
    return v - (1 << bits) if v >> (bits - 1) else v


def unpack(vec, n, bits):
    v = int(vec)
    return np.array([signed((v >> (bits * i)) & ((1 << bits) - 1), bits) for i in range(n)])


async def setup(dut):
    cocotb.start_soon(Clock(dut.clk_i, 976, "ns").start())
    dut.rst_ni.value = 0
    dut.cmd_valid_i.value = 0
    dut.cmd_i.value = 0
    dut.x_i.value = 0
    dut.tx_i.value = 0
    dut.th_i.value = 0
    dut.ld_we_i.value = 0
    dut.ld_sel_i.value = 0
    dut.ld_addr_i.value = 0
    dut.ld_data_i.value = 0
    await ClockCycles(dut.clk_i, 3)
    dut.rst_ni.value = 1
    await ClockCycles(dut.clk_i, 2)


async def load(dut, m):
    ab, c = pack_image(m)
    dut.ld_we_i.value = 1
    for sel, words in ((0, ab), (1, c)):
        dut.ld_sel_i.value = sel
        for a, w in enumerate(words):
            dut.ld_addr_i.value = a
            dut.ld_data_i.value = int(w)
            await RisingEdge(dut.clk_i)
    dut.ld_we_i.value = 0
    dut.tx_i.value = m.tx
    dut.th_i.value = m.th
    await RisingEdge(dut.clk_i)


async def command(dut, cmd, x=None):
    """Issue a command and return the number of cycles until done."""
    if x is not None:
        dut.x_i.value = sum((int(v) & 0xFF) << (8 * j) for j, v in enumerate(x))
    dut.cmd_valid_i.value = 1
    dut.cmd_i.value = cmd
    await RisingEdge(dut.clk_i)
    dut.cmd_valid_i.value = 0
    for n in range(1, MAX_CYCLES + 1):
        await RisingEdge(dut.clk_i)
        await ReadOnly()
        if int(dut.done_o.value):
            await RisingEdge(dut.clk_i)
            return n
    raise AssertionError(f"command {cmd} did not finish within {MAX_CYCLES} cycles")


async def check_clip(dut, m, feats, tag):
    x_all = m.x_from_features(feats[None])[0]
    st = m.init_state(1)
    await command(dut, CMD_RESET)
    worst = 0
    st["saturated"] = 0
    for t in range(len(x_all)):
        cycles = await command(dut, CMD_STEP, x_all[t])
        worst = max(worst, cycles)
        m.step(st, x_all[t][None])
        mem = np.concatenate([st["m_rz"], st["m_nx"], st["m_nh"]], axis=1)
        st["saturated"] += int(np.count_nonzero((mem == 32767) | (mem == -32768)))
        got_h = unpack(dut.h_o.value, 64, 8)
        assert np.array_equal(got_h, st["h"][0]), f"{tag} frame {t}: h differs at units {np.flatnonzero(got_h != st['h'][0])}"
    await command(dut, CMD_DECIDE)
    logits = m.logits(st["h"])[0]
    got_score = unpack(dut.score_o.value, 12, 16)
    assert np.array_equal(got_score, np.clip(logits, -32768, 32767)), f"{tag}: scores {got_score} vs {logits}"
    best, margin = decide(logits)
    assert int(dut.best_o.value) == best and int(dut.margin_o.value) == margin, \
        f"{tag}: decision ({int(dut.best_o.value)}, {int(dut.margin_o.value)}) vs ({best}, {margin})"
    assert int(dut.nz_x_o.value) == st["nz_x"] and int(dut.nz_h_o.value) == st["nz_h"]
    return best, worst, st


@cocotb.test()
async def test_trained_clips(dut):
    """The trained model on test-set clips: bit-exact h every frame, scores, decision."""
    m, feats, labels = load_trained()
    await setup(dut)
    await load(dut, m)
    n_clips = int(os.getenv("GRU_CLIPS", "6"))
    correct, worst, macs, dense = 0, 0, 0, 0
    reads0 = int(dut.wm_reads_o.value)
    for i in range(n_clips):
        best, w, st = await check_clip(dut, m, feats[i], f"clip {i}")
        correct += best == labels[i]
        worst = max(worst, w)
        macs += st["nz_x"] + st["nz_h"]
        dense += feats.shape[1] * 80
    reads = int(dut.wm_reads_o.value) - reads0
    dut._log.info(f"{correct}/{n_clips} correct, worst step {worst} cycles, column density "
                  f"{macs / dense:.3f}, weight reads {reads} (dense would be {dense * 48 + n_clips * 96})")
    assert worst < MAX_CYCLES


@cocotb.test()
async def test_saturation_stress(dut):
    """Large random weights with zero thresholds: every delta is active, memories saturate."""
    rng = np.random.default_rng(11)
    m = random_model(rng, 110)
    await setup(dut)
    await load(dut, m)
    feats = rng.choice([0, 255], (10, 16))            # full-swing inputs, every delta maximal
    _, worst, st = await check_clip(dut, m, feats, "stress")
    assert st["saturated"] > 0, "stress case did not saturate"
    dut._log.info(f"worst dense step {worst} cycles, {st['saturated']} saturated memory values over the clip")
    assert worst < MAX_CYCLES


@cocotb.test()
async def test_ties_and_threshold_edges(dut):
    """Deltas exactly at the threshold are skipped, and equal logits give margin 0."""
    rng = np.random.default_rng(5)
    m = random_model(rng, 20)
    m.tx, m.th = 4, 4
    m.w_fc[:] = 0
    m.b_fc[:] = 0
    m.b_fc[3] = m.b_fc[7] = 50                 # tie between classes 3 and 7
    await setup(dut)
    await load(dut, m)
    base = rng.integers(60, 120, 16)
    feats = np.stack([base, base + 4, base - 4, base + 5, base + 9])   # |dx| = 4 is skipped, 5 is not
    best, _, _ = await check_clip(dut, m, feats, "edges")
    assert best == 3 and int(dut.margin_o.value) == 0


def main():
    sim = os.getenv("SIM", "icarus")
    rtl = HERE / "../../../rtl"
    bd = HERE / "sim_build" / "dw_gru_core"
    runner = get_runner(sim)
    runner.build(sources=[rtl / "dw_gru_core.sv", HERE / "dw_gru_core_tbw.sv"], hdl_toplevel="dw_gru_core_tbw",
                 always=True, build_args=["-g2012"] if sim == "icarus" else ["--timing"],
                 build_dir=bd, timescale=("1ns", "1ps"))
    runner.test(hdl_toplevel="dw_gru_core_tbw", test_module="test_dw_gru_core", test_dir=HERE, build_dir=bd)


if __name__ == "__main__":
    main()

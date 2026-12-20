# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Bit-exact test of dw_feat against the golden model (filterbank.py, features.py).
# Run inside the container: python3 test_dw_feat.py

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

from dwmodel.features import features_from_pcm  # noqa: E402
from dwmodel.filterbank import design_filterbank, iir_bank  # noqa: E402

NCH = 16


def pack(vals, width):
    v = 0
    for i, x in enumerate(vals):
        v |= (int(x) & ((1 << width) - 1)) << (width * i)
    return v


async def run_pcm(dut, pcm, coefs):
    cocotb.start_soon(Clock(dut.clk_i, 976, "ns").start())
    dut.rst_ni.value = 0
    dut.pcm_valid_i.value = 0
    dut.pcm_i.value = 0
    dut.coef_b_i.value = pack(coefs.b, 16)
    dut.coef_a1_i.value = pack(coefs.a1, 16)
    dut.coef_a2_i.value = pack(coefs.a2, 16)
    await ClockCycles(dut.clk_i, 3)
    dut.rst_ni.value = 1
    ys, feats = [], []

    async def collect():
        while True:
            await RisingEdge(dut.clk_i)
            await ReadOnly()
            if int(dut.y_valid_o.value):
                ys.append((int(dut.y_ch_o.value), dut.y_o.value.to_signed()))
            if int(dut.feat_valid_o.value):
                f = int(dut.feat_o.value)
                feats.append([(f >> (8 * c)) & 0xFF for c in range(NCH)])

    cocotb.start_soon(collect())
    for x in pcm:
        await RisingEdge(dut.clk_i)
        dut.pcm_i.value = int(x)
        dut.pcm_valid_i.value = 1
        await RisingEdge(dut.clk_i)
        dut.pcm_valid_i.value = 0
        await ClockCycles(dut.clk_i, 62)
    await ClockCycles(dut.clk_i, 70)
    y = np.zeros((len(pcm), NCH), dtype=np.int64)
    for k, (c, v) in enumerate(ys):
        assert c == k % NCH, (k, c)
        y[k // NCH, c] = v
    return y, np.array(feats, dtype=np.int64)


async def check(dut, pcm):
    coefs = design_filterbank()
    y, feats = await run_pcm(dut, pcm, coefs)
    y_exp = iir_bank(pcm, coefs)
    f_exp = features_from_pcm(pcm, coefs)
    bad = np.argwhere(y != y_exp)
    assert len(bad) == 0, f"filter output differs at (sample, channel) {bad[:5].tolist()}"
    assert feats.shape == f_exp.shape, (feats.shape, f_exp.shape)
    assert np.array_equal(feats, f_exp), np.argwhere(feats != f_exp)[:5].tolist()
    return feats


@cocotb.test()
async def test_noise_full_scale(dut):
    pcm = np.clip(np.random.default_rng(3).normal(0, 12000, 3 * 256), -32768, 32767).astype(np.int64)
    pcm[100:110] = 32767          # saturation corners
    pcm[110:120] = -32768
    await check(dut, pcm)


@cocotb.test()
async def test_chirp_and_silence(dut):
    t = np.arange(2 * 256) / 16000
    chirp = np.rint(8000 * np.sin(2 * np.pi * (100 * t + 90000 * t ** 2))).astype(np.int64)
    pcm = np.concatenate([chirp, np.zeros(256, dtype=np.int64)])
    feats = await check(dut, pcm)
    assert feats[0].max() > 0


def main():
    sim = os.getenv("SIM", "icarus")
    rtl = HERE / "../../../rtl"
    bd = HERE / "sim_build" / "dw_feat"
    runner = get_runner(sim)
    runner.build(sources=[rtl / "dw_feat.sv"], hdl_toplevel="dw_feat", always=True,
                 build_args=["-g2012"] if sim == "icarus" else ["--timing"],
                 build_dir=bd, timescale=("1ns", "1ps"))
    runner.test(hdl_toplevel="dw_feat", test_module="test_dw_feat", test_dir=HERE, build_dir=bd)


if __name__ == "__main__":
    main()

# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Bit-exact test of dw_cic against the golden model (model/dwmodel/pdm.py).
# Run inside the container: python3 test_dw_cic.py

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

from dwmodel.pdm import cic_decimate, cic_to_pcm, pcm_to_pdm  # noqa: E402


async def run_bits(dut, bits, gain):
    cocotb.start_soon(Clock(dut.clk_i, 976, "ns").start())   # 1.024 MHz
    dut.rst_ni.value = 0
    dut.en_i.value = 0
    dut.pdm_i.value = 0
    dut.gain_i.value = gain
    await ClockCycles(dut.clk_i, 3)
    dut.rst_ni.value = 1
    out = []

    async def collect():
        while True:
            await RisingEdge(dut.clk_i)
            await ReadOnly()
            if int(dut.pcm_valid_o.value):
                out.append(dut.pcm_o.value.to_signed())

    cocotb.start_soon(collect())
    for b in bits:
        await RisingEdge(dut.clk_i)
        dut.en_i.value = 1
        dut.pdm_i.value = int(b)
    await RisingEdge(dut.clk_i)
    dut.en_i.value = 0
    await ClockCycles(dut.clk_i, 4)
    return np.array(out, dtype=np.int64)


@cocotb.test()
async def test_random_bits_gain0(dut):
    bits = np.random.default_rng(1).integers(0, 2, size=64 * 60)
    got = await run_bits(dut, bits, 0)
    exp = cic_to_pcm(cic_decimate(bits), 0)
    assert len(got) == len(exp), (len(got), len(exp))
    assert np.array_equal(got, exp), np.flatnonzero(got != exp)[:10]


@cocotb.test()
async def test_quiet_sine_gain8_saturation(dut):
    t = np.arange(400) / 16000
    bits = pcm_to_pdm(0.02 * np.sin(2 * np.pi * 440 * t), level=1.0)
    got = await run_bits(dut, bits, 8)
    exp = cic_to_pcm(cic_decimate(bits), 8)
    assert np.array_equal(got, exp), np.flatnonzero(got != exp)[:10]
    assert exp.max() == 32767 or exp.min() == -32768 or np.abs(exp).max() > 1000


@cocotb.test()
async def test_all_ones_full_scale(dut):
    bits = np.ones(64 * 12, dtype=np.uint8)
    got = await run_bits(dut, bits, 0)
    exp = cic_to_pcm(cic_decimate(bits), 0)
    assert np.array_equal(got, exp)
    assert got[-1] == 32767


def main():
    sim = os.getenv("SIM", "icarus")
    rtl = HERE / "../../../rtl"
    runner = get_runner(sim)
    runner.build(sources=[rtl / "dw_cic.sv"], hdl_toplevel="dw_cic", always=True,
                 build_args=["-g2012"] if sim == "icarus" else ["--timing"],
                 build_dir=HERE / "sim_build" / "dw_cic", timescale=("1ns", "1ps"))
    runner.test(hdl_toplevel="dw_cic", test_module="test_dw_cic", test_dir=HERE,
                build_dir=HERE / "sim_build" / "dw_cic")


if __name__ == "__main__":
    main()

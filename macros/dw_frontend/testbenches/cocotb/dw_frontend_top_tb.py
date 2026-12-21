# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Macro testbench of dw_frontend_top (make sim-rtl-cocotb, make sim-gl-cocotb with GL=1):
# SPI register access, PDM to features against the golden model, PCM test mode.
# Same tests as unit/test_dw_frontend_top.py, plus the gate-level option of the template.

import os
import sys
from pathlib import Path

import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge, FallingEdge, ReadOnly, Timer
from cocotb_tools.runner import get_runner

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "model"))

from dwmodel.features import features_from_pcm, features_from_pdm  # noqa: E402
from dwmodel.filterbank import design_filterbank  # noqa: E402
from dwmodel.pdm import pcm_to_pdm  # noqa: E402

CLK_NS = 976
SCK_HALF = 5          # clk cycles per SCK half period: SCK = clk/10


class Spi:
    def __init__(self, dut):
        self.dut = dut
        dut.spi_sck_i.value = 0
        dut.spi_cs_ni.value = 1
        dut.spi_mosi_i.value = 0

    async def _xfer_bits(self, out_bits):
        d = self.dut
        got = []
        for b in out_bits:
            d.spi_mosi_i.value = b
            await ClockCycles(d.clk_i, SCK_HALF)
            d.spi_sck_i.value = 1
            got.append(int(d.spi_miso_o.value))      # sample MISO at the rising edge
            await ClockCycles(d.clk_i, SCK_HALF)
            d.spi_sck_i.value = 0
        return got

    @staticmethod
    def _bits(v, n):
        return [(v >> (n - 1 - i)) & 1 for i in range(n)]

    async def write(self, addr, words):
        d = self.dut
        d.spi_cs_ni.value = 0
        await ClockCycles(d.clk_i, SCK_HALF)
        bits = self._bits(0x02, 8) + self._bits(addr, 16)
        for w in words:
            bits += self._bits(w & 0xFFFFFFFF, 32)
        await self._xfer_bits(bits)
        await ClockCycles(d.clk_i, SCK_HALF)
        d.spi_cs_ni.value = 1
        await ClockCycles(d.clk_i, 2 * SCK_HALF)

    async def read(self, addr, n):
        d = self.dut
        d.spi_cs_ni.value = 0
        await ClockCycles(d.clk_i, SCK_HALF)
        got = await self._xfer_bits(self._bits(0x03, 8) + self._bits(addr, 16) + [0] * 8 + [0] * (32 * n))
        await ClockCycles(d.clk_i, SCK_HALF)
        d.spi_cs_ni.value = 1
        await ClockCycles(d.clk_i, 2 * SCK_HALF)
        data = got[32:]
        return [int("".join(map(str, data[32 * i : 32 * i + 32])), 2) for i in range(n)]


async def setup(dut, test_mode=0):
    cocotb.start_soon(Clock(dut.clk_i, CLK_NS, "ns").start())
    dut.rst_ni.value = 0
    dut.pdm_i.value = 0
    dut.test_mode_i.value = test_mode
    # GRU side of the macro: idle classifier (no wake, not busy, external reads return 0)
    dut.wake_i.value = 0
    dut.gru_busy_i.value = 0
    dut.ext_rdata_i.value = 0
    spi = Spi(dut)
    await ClockCycles(dut.clk_i, 4)
    dut.rst_ni.value = 1
    await ClockCycles(dut.clk_i, 4)
    return spi


def unpack_feats(words):
    return [(words[c // 4] >> (8 * (c % 4))) & 0xFF for c in range(16)]


@cocotb.test()
async def test_registers(dut):
    spi = await setup(dut)
    assert (await spi.read(0x0000, 1))[0] == 0x44570001
    await spi.write(0x0001, [0x0000_0051])            # front end on, gain 5
    await spi.write(0x0007, [3])
    ctrl, = await spi.read(0x0001, 1)
    assert ctrl == 0x51, hex(ctrl)
    c = design_filterbank()
    w = await spi.read(0x0010 + 2 * 3, 2)             # channel 3 coefficients, burst read
    assert w[0] == ((int(c.a1[3]) & 0xFFFF) << 16) | (int(c.b[3]) & 0xFFFF), hex(w[0])
    assert w[1] == int(c.a2[3]) & 0xFFFF
    await spi.write(0x0012, [0x1234_5678, 0x0000_9ABC])  # burst write channel 1
    w = await spi.read(0x0012, 2)
    assert w == [0x1234_5678, 0x9ABC], [hex(x) for x in w]
    assert (await spi.read(0x0007, 1))[0] == 3


@cocotb.test()
async def test_pdm_to_features(dut):
    spi = await setup(dut)
    t = np.arange(3 * 256) / 16000
    audio = 0.6 * np.sin(2 * np.pi * (150 * t + 4000 * t ** 2))
    bits = pcm_to_pdm(audio, level=0.5)
    n_frames = len(bits) // (64 * 256)
    got = []

    async def drive():
        for b in bits:
            dut.pdm_i.value = int(b)
            await RisingEdge(dut.clk_i)

    cocotb.start_soon(drive())
    for _ in range(n_frames - 1):       # the last frame may not complete because of the start offset
        while True:
            await RisingEdge(dut.clk_i)
            await ReadOnly()
            if int(dut.frame_o.value):
                break
        await FallingEdge(dut.clk_i)
        got.append(unpack_feats(await spi.read(0x0040, 4)))
    status, = await spi.read(0x0002, 1)
    assert status & 0xFFFF == len(got)
    # The CIC integrates k zeros between reset release and the first stimulus bit: find k, then
    # require every frame to match the golden model with that one offset.
    got = np.array(got)
    matches = [k for k in range(64)
               if np.array_equal(features_from_pdm(np.concatenate([np.zeros(k, np.uint8), bits]))[: len(got)], got)]
    dut._log.info(f"start offsets that match all {len(got)} frames: {matches}")
    assert matches and matches[0] <= 8, matches   # a one-sample shift rarely changes an 8-bit log feature


@cocotb.test()
async def test_pcm_test_mode(dut):
    spi = await setup(dut, test_mode=1)
    t = np.arange(256) / 16000
    pcm = np.rint(9000 * np.sin(2 * np.pi * 1000 * t)).astype(np.int64)
    for x in pcm:
        await spi.write(0x0008, [int(x) & 0xFFFF])
    await ClockCycles(dut.clk_i, 80)
    got = unpack_feats(await spi.read(0x0040, 4))
    assert got == features_from_pcm(pcm)[0].tolist()



def dw_frontend_top_runner():
    sim = os.getenv("SIM", "icarus")
    gl = os.getenv("GL", "0").strip().lower() in ("1", "true", "yes", "on")
    pdk_root = Path(os.getenv("PDK_ROOT", Path("~/.ciel").expanduser()))
    pdk = os.getenv("PDK", "ihp-sg13g2")
    scl = os.getenv("SCL", "sg13g2_stdcell")
    rtl = HERE / "../../rtl"
    if gl:
        srcs = [pdk_root / pdk / "libs.ref" / scl / "verilog" / f"{scl}.v",
                pdk_root / pdk / "libs.ref" / scl / "verilog" / "sg13g2_udp.v",
                HERE / "../../final/nl/dw_frontend_top.nl.v"]
        defines = {}   # unpowered netlist: USE_POWER_PINS must not be defined at all
    else:
        srcs = [rtl / "constants.sv"] + [rtl / f for f in
                ("dw_cic.sv", "dw_feat.sv", "dw_spi.sv", "dw_regs.sv", "dw_frontend_top.sv")]
        defines = {}
    bd = HERE / "sim_build"
    runner = get_runner(sim)
    runner.build(sources=srcs, hdl_toplevel="dw_frontend_top", defines=defines, always=True,
                 includes=[rtl], build_args=["-g2012", "-DSIM", "-gno-specify"] if sim == "icarus" else ["--timing"],
                 build_dir=bd, waves=True, timescale=("1ns", "1ps"))
    runner.test(hdl_toplevel="dw_frontend_top", test_module="dw_frontend_top_tb", test_dir=HERE,
                build_dir=bd, waves=True)


if __name__ == "__main__":
    dw_frontend_top_runner()

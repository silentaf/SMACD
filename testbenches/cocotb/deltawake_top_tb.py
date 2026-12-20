# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0

"""Chip-level cocotb testbench for deltawake_top (make sim-rtl-cocotb, make sim-gl-cocotb).

Drives only the bondpads, the way the PYNQ-Z2 test board will:

  input_PAD[0] pdm_data   input_PAD[1] test_mode   input_PAD[2] spi_sck
  input_PAD[3] spi_cs_n   input_PAD[4] spi_mosi
  output_PAD[0] mic_clk   output_PAD[1] spi_miso   output_PAD[2] wake
  output_PAD[3] irq       output_PAD[4] frame      output_PAD[12:5] dbg[7:0]

The bit-exact feature checks live in the macro testbench
(macros/dw_frontend/testbenches/cocotb). This one checks the pad ring, the core wiring and the
microphone clock gate.
"""

import os
import random
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge, FallingEdge, ReadOnly
from cocotb_tools.runner import get_runner

sim      = os.getenv("SIM", "icarus")
pdk_root = Path(os.getenv("PDK_ROOT", Path("~/.ciel").expanduser()))
pdk      = os.getenv("PDK", "ihp-sg13g2")
scl      = os.getenv("SCL", "sg13g2_stdcell")
# GL=1 selects the gate-level netlist; anything else stays in RTL mode.
gl       = os.getenv("GL", "0").strip().lower() in ("1", "true", "yes", "on")

hdl_toplevel = "deltawake_top"

CLK_NS   = 976        # 1.024 MHz
SCK_HALF = 5          # clk cycles per SCK half period: SCK = clk/10 (limit: clk/8)
FRAME    = 16384      # clk cycles per 16 ms frame

IN_PDM, IN_TEST, IN_SCK, IN_CS, IN_MOSI = range(5)
OUT_MIC_CLK, OUT_MISO, OUT_WAKE, OUT_IRQ, OUT_FRAME = range(5)

REG_ID, REG_CTRL, REG_STATUS, REG_IRQ, REG_FEAT = 0x0000, 0x0001, 0x0002, 0x0003, 0x0040


class Pads:
    """Keeps the input pad vector, since single bits of a packed port cannot be driven alone."""

    def __init__(self, dut):
        self.dut = dut
        self.v = 1 << IN_CS            # chip select idle high, everything else low
        self.dut.input_PAD.value = self.v

    def set(self, bit, val):
        self.v = (self.v & ~(1 << bit)) | ((val & 1) << bit)
        self.dut.input_PAD.value = self.v

    def out(self, bit):
        return int(self.dut.output_PAD.value[bit])   # LogicArray index = bit number


class Spi:
    def __init__(self, dut, pads):
        self.dut, self.p = dut, pads

    async def _xfer(self, bits):
        got = []
        for b in bits:
            self.p.set(IN_MOSI, b)
            await ClockCycles(self.dut.clk_PAD, SCK_HALF)
            self.p.set(IN_SCK, 1)
            got.append(self.p.out(OUT_MISO))
            await ClockCycles(self.dut.clk_PAD, SCK_HALF)
            self.p.set(IN_SCK, 0)
        return got

    @staticmethod
    def _bits(v, n):
        return [(v >> (n - 1 - i)) & 1 for i in range(n)]

    async def _frame(self, bits):
        self.p.set(IN_CS, 0)
        await ClockCycles(self.dut.clk_PAD, SCK_HALF)
        got = await self._xfer(bits)
        await ClockCycles(self.dut.clk_PAD, SCK_HALF)
        self.p.set(IN_CS, 1)
        await ClockCycles(self.dut.clk_PAD, 2 * SCK_HALF)
        return got

    async def write(self, addr, words):
        bits = self._bits(0x02, 8) + self._bits(addr, 16)
        for w in words:
            bits += self._bits(w & 0xFFFFFFFF, 32)
        await self._frame(bits)

    async def read(self, addr, n=1):
        got = await self._frame(self._bits(0x03, 8) + self._bits(addr, 16) + [0] * (8 + 32 * n))
        data = got[32:]
        return [int("".join(map(str, data[32 * i: 32 * i + 32])), 2) for i in range(n)]


async def start_up(dut):
    if gl:
        dut.VDD.value, dut.VSS.value, dut.IOVDD.value, dut.IOVSS.value = 1, 0, 1, 0
    pads = Pads(dut)
    dut.rst_n_PAD.value = 0
    cocotb.start_soon(Clock(dut.clk_PAD, CLK_NS, "ns").start())
    await ClockCycles(dut.clk_PAD, 4)
    dut.rst_n_PAD.value = 1
    await ClockCycles(dut.clk_PAD, 4)
    return pads, Spi(dut, pads)


async def count_rising(dut, sig_bit, pads, cycles):
    """Count rising edges of an output pad, sampled at both clock edges, over `cycles` clocks."""
    n, last = 0, pads.out(sig_bit)
    for _ in range(cycles):
        for edge in (RisingEdge(dut.clk_PAD), FallingEdge(dut.clk_PAD)):
            await edge
            await ReadOnly()
            v = pads.out(sig_bit)
            n += int(v == 1 and last == 0)
            last = v
    await RisingEdge(dut.clk_PAD)                    # leave the ReadOnly phase before returning
    return n


@cocotb.test()
async def test_id_and_ctrl(dut):
    """The SPI slave answers through the pad ring, and registers read back."""
    pads, spi = await start_up(dut)
    assert (await spi.read(REG_ID))[0] == 0x44570001
    assert (await spi.read(REG_CTRL))[0] == 0x1, "front end is on after reset"
    await spi.write(REG_CTRL, [0x51])
    assert (await spi.read(REG_CTRL))[0] == 0x51
    assert pads.out(OUT_WAKE) == 0


@cocotb.test()
async def test_mic_clk_gate(dut):
    """mic_clk is off after reset and becomes a full-rate copy of clk when CTRL[3] is set."""
    pads, spi = await start_up(dut)
    assert await count_rising(dut, OUT_MIC_CLK, pads, 64) == 0
    await spi.write(REG_CTRL, [0x1 | 0x8])
    assert await count_rising(dut, OUT_MIC_CLK, pads, 64) == 64
    await spi.write(REG_CTRL, [0x1])
    assert await count_rising(dut, OUT_MIC_CLK, pads, 64) == 0


@cocotb.test()
async def test_frames_and_irq(dut):
    """PDM noise in: one frame pulse per 16 ms, the feature IRQ fires and clears, features read."""
    pads, spi = await start_up(dut)
    await spi.write(REG_IRQ, [0x1])                  # enable the new-feature interrupt
    rng = random.Random(2027)

    async def pdm():
        while True:
            await FallingEdge(dut.clk_PAD)
            pads.set(IN_PDM, rng.getrandbits(1))

    cocotb.start_soon(pdm())

    frames = 0
    for _ in range(2):
        for _ in range(FRAME + 64):
            await RisingEdge(dut.clk_PAD)
            await ReadOnly()
            if pads.out(OUT_FRAME):
                frames += 1
                break
        else:
            assert False, "no frame pulse within one frame period"
        for _ in range(200):                         # features follow the frame pulse closely
            await FallingEdge(dut.clk_PAD)
            if pads.out(OUT_IRQ):
                break
        else:
            assert False, "feature IRQ did not fire"
        feats = await spi.read(REG_FEAT, 4)
        assert any(feats), "random PDM must give non-zero features"
        await spi.write(REG_IRQ, [0x1 | (1 << 16)])  # write 1 to clear
        await ClockCycles(dut.clk_PAD, 2)
        assert pads.out(OUT_IRQ) == 0
    status = (await spi.read(REG_STATUS))[0]
    assert status & 0xFFFF == frames == 2, hex(status)
    assert pads.out(OUT_WAKE) == 0


def deltawake_top_runner():
    proj_path = Path(__file__).resolve().parent
    root_path = proj_path.parent.parent
    fe = root_path / "macros/dw_frontend"

    sources  = []
    includes = [root_path / "rtl", fe / "rtl"]

    if gl:
        sources += [pdk_root / pdk / "libs.ref" / scl / "verilog" / f"{scl}.v",
                    pdk_root / pdk / "libs.ref" / scl / "verilog" / "sg13g2_udp.v",
                    root_path / f"netlist/nl/{hdl_toplevel}.nl.v",
                    fe / "final/nl/dw_frontend_top.nl.v"]
    else:
        sources += [root_path / "rtl/deltawake_top.sv", root_path / "rtl/deltawake_core.sv"]
        sources += [fe / "rtl" / f for f in ("constants.sv", "dw_cic.sv", "dw_feat.sv", "dw_spi.sv",
                                             "dw_regs.sv", "dw_frontend_top.sv")]

    sources += [
        root_path / "ip/sg13g2_ip__bondpad_70x70/final/vh/sg13g2_ip__bondpad_70x70.vh",
        root_path / "ip/sg13g2_io_custom/verilog/sg13g2_io.v",
    ]

    if sim == "icarus":
        # -gno-specify: the SCL Verilog uses `ifnone` with edge-sensitive paths, which iverilog
        # cannot parse.
        build_args = ["-g2012", "-DSIM", "-gno-specify"]
    else:
        build_args = ["--timing", "--trace", "--trace-fst", "--trace-structs"]

    runner = get_runner(sim)
    runner.build(sources=sources, hdl_toplevel=hdl_toplevel, defines={}, always=True,
                 includes=includes, build_args=build_args, waves=True, timescale=("1ns", "1ps"))
    runner.test(hdl_toplevel=hdl_toplevel, test_module="deltawake_top_tb", waves=True)


if __name__ == "__main__":
    deltawake_top_runner()

# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0

"""Chip-level cocotb testbench for deltawake_top (make sim-rtl-cocotb, make sim-gl-cocotb).

Drives only the bondpads, the way the PYNQ-Z2 test board will:

  input_PAD[0] pdm_data   input_PAD[1] test_mode   input_PAD[2] spi_sck
  input_PAD[3] spi_cs_n   input_PAD[4] spi_mosi
  output_PAD[0] mic_clk   output_PAD[1] spi_miso   output_PAD[2] wake
  output_PAD[3] irq       output_PAD[4] frame      output_PAD[12:5] dbg[7:0]

The bit-exact feature checks live in the macro testbenches (macros/*/testbenches/cocotb). This one
checks the pad ring, the core wiring and the microphone clock gate, and in RTL runs a keyword from
audio to the wake pin (test_wake_from_audio, about 3.5 M clock cycles).
"""

import os
import random
import sys
from pathlib import Path

import numpy as np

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
REG_DELTA_TH, REG_OFFSET, REG_RESULT = 0x0005, 0x0030, 0x0056

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "model"))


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



@cocotb.test()
async def test_gru_bus(dut):
    """GRU registers and the three bus-visible SRAMs answer through the pads."""
    pads, spi = await start_up(dut)
    assert (await spi.read(REG_DELTA_TH))[0] == 3 | (12 << 8)
    await spi.write(REG_DELTA_TH, [5 | (9 << 8)])
    assert (await spi.read(REG_DELTA_TH))[0] == 5 | (9 << 8)
    for a, x in ((0x1000, 0x12345678), (0x17FF, 0x9ABCDEF0), (0x1800, 0x0F0F0F0F), (0x2000, 0xCAFEF00D)):
        await spi.write(a, [x])
        got = await spi.read(a)
        dut._log.info(f"{a:#06x}: wrote {x:#010x} read {got[0]:#010x}")
        assert got[0] == x, hex(a)

@cocotb.test(skip=gl)
async def test_wake_from_audio(dut):
    """Load the keyword model over SPI, play a keyword in quiet noise as PDM into the pad, and check
    the trigger, the decision and the wake pin against the bit-exact model run on the features the
    chip reports. RTL only: at gate level this would take hours in Icarus."""
    from dwmodel.gru_int import IntGru, decide
    from dwmodel.pdm import pcm_to_pdm
    from dwmodel.weights_image import pack_image

    v = np.load(ROOT / "macros/dw_gru/testbenches/vectors/gru_trained.npz")
    m = IntGru(v["w_ih"], v["w_hh"], v["b_ih"], v["b_hh"], v["w_fc"], v["b_fc"], v["offset"],
               int(v["tx"]), int(v["th"]))
    w = np.load(ROOT / "testbenches/vectors/wake_stream.npz")
    bits = pcm_to_pdm(w["pcm"] / 32768.0, level=0.5)
    pads, spi = await start_up(dut)

    idle = [True]

    async def pdm():
        k = 0
        while idle[0]:                               # alternating bits: mid-scale silence
            await FallingEdge(dut.clk_PAD)
            pads.set(IN_PDM, k & 1)
            k += 1
        for b in bits:
            await FallingEdge(dut.clk_PAD)
            pads.set(IN_PDM, int(b))
        idle[0] = True
        while True:
            await FallingEdge(dut.clk_PAD)
            pads.set(IN_PDM, k & 1)
            k += 1

    cocotb.start_soon(pdm())

    ab, c = pack_image(m)
    await spi.write(0x1000, [int(x) for x in ab[:2048]])
    await spi.write(0x1800, [int(x) for x in ab[2048:]])
    await spi.write(0x2000, [int(x) for x in c])
    off = np.asarray(m.offset, dtype=np.int64)
    await spi.write(REG_OFFSET, [sum(int(off[4 * i + k]) << (8 * k) for k in range(4)) for i in range(4)])
    await spi.write(REG_DELTA_TH, [m.tx | (m.th << 8)])
    for a, x in ((0x1000, ab[0]), (0x1FFF, ab[4095]), (0x2000 + 192, c[192])):
        assert (await spi.read(a))[0] == int(x), hex(a)
    await spi.write(REG_IRQ, [0x2])                  # wake interrupt only

    async def next_frame():
        for _ in range(FRAME + 64):
            await RisingEdge(dut.clk_PAD)
            await ReadOnly()
            if pads.out(OUT_FRAME):
                await FallingEdge(dut.clk_PAD)
                return
        assert False, "no frame pulse"

    idle[0] = False                                  # start the audio
    await next_frame()
    await next_frame()                               # this frame is all audio
    await spi.write(REG_CTRL, [0x3])                 # front end and GRU on, between two frames
    feats, wake_frame = [], None
    n_frames = len(bits) // FRAME - 3
    for f in range(n_frames):
        await next_frame()
        words = await spi.read(REG_FEAT, 4)
        feats.append([(words[ch // 4] >> (8 * (ch % 4))) & 0xFF for ch in range(16)])
        if wake_frame is None and pads.out(OUT_WAKE):
            wake_frame = f
    for _ in range(3 * FRAME):                       # let the last decision finish
        await RisingEdge(dut.clk_PAD)
        if wake_frame is None and pads.out(OUT_WAKE):
            wake_frame = n_frames
    feats = np.array(feats, dtype=np.uint8)

    # the reference: dw_gru_top window rules at reset values, on the reported features
    cnt, floor, trig = 0, None, None
    for f, x in enumerate(feats):
        e = int(np.sum(x.astype(np.int64) - off))
        floor = e + 4 if floor is None else (e if e < floor else floor + 4)
        cnt = cnt + 1 if e - floor > 200 else 0
        if cnt >= 2:
            trig = f
            break
    assert trig is not None, "the model does not trigger on the reported features"
    s = trig - min(6, trig)
    assert s + 62 <= len(feats), "stream too short for the window"
    st = m.init_state(1)
    for x in feats[s:s + 62]:
        m.step(st, m.x_from_features(x[None]))
    best, margin = decide(m.logits(st["h"])[0])
    res = (await spi.read(REG_RESULT))[0]
    dut._log.info(f"trigger at frame {trig}, model best {best} margin {margin}, chip RESULT {res:#010x}, "
                  f"wake pin high from frame {wake_frame}, label {int(w['label'])}")
    assert (res & 0xF, res >> 16) == (best, margin)
    assert best == int(w["label"])
    # the decision follows the last window frame by one GRU step (about 4400 cycles)
    assert wake_frame is not None and s + 61 <= wake_frame <= s + 63, (s, wake_frame)
    assert pads.out(OUT_IRQ) == 1
    assert ((await spi.read(REG_STATUS))[0] >> 17) & 0x3 == 0b01      # wake pending, GRU not busy
    await spi.write(REG_IRQ, [0x2 | (0x2 << 16)])
    await ClockCycles(dut.clk_PAD, 2)
    assert pads.out(OUT_WAKE) == 0



def deltawake_top_runner():
    proj_path = Path(__file__).resolve().parent
    root_path = proj_path.parent.parent
    fe = root_path / "macros/dw_frontend"
    gru = root_path / "macros/dw_gru"
    sram = pdk_root / pdk / "libs.ref/sg13g2_sram/verilog"
    srams = [sram / f"RM_IHPSG13_1P_{n}_c2_bm_bist.v" for n in ("2048x32", "256x32", "64x64")]
    srams += [sram / "RM_IHPSG13_1P_core_behavioral_bm_bist.v"]

    sources  = []
    includes = [root_path / "rtl", fe / "rtl"]

    if gl:
        sources += [pdk_root / pdk / "libs.ref" / scl / "verilog" / f"{scl}.v",
                    pdk_root / pdk / "libs.ref" / scl / "verilog" / "sg13g2_udp.v",
                    root_path / f"netlist/nl/{hdl_toplevel}.nl.v",
                    fe / "final/nl/dw_frontend_top.nl.v"] + srams
    else:
        sources += [root_path / "rtl/deltawake_top.sv", root_path / "rtl/deltawake_core.sv"]
        sources += [fe / "rtl" / f for f in ("constants.sv", "dw_cic.sv", "dw_feat.sv", "dw_spi.sv",
                                             "dw_regs.sv", "dw_frontend_top.sv")]
        sources += [gru / "rtl/dw_gru_core.sv", gru / "rtl/dw_gru_top.sv"] + srams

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
    runner.build(sources=sources, hdl_toplevel=hdl_toplevel, defines={"FUNCTIONAL": 1}, always=True,
                 includes=includes, build_args=build_args, waves=True, timescale=("1ns", "1ps"))
    runner.test(hdl_toplevel=hdl_toplevel, test_module="deltawake_top_tb", waves=True)


if __name__ == "__main__":
    deltawake_top_runner()

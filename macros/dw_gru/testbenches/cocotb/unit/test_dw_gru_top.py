# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: System test of dw_gru_top with the IHP SRAM behavioural models: register bus, SRAM
# load and readback, and a full decision window (energy trigger, pre-trigger ring buffer, frame
# feeding, decision, wake) against the integer model and a Python copy of the window rules.
# Run inside the container: python3 test_dw_gru_top.py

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
PERIOD = 6000          # clock cycles between frames in this test (16384 on the chip)


def load_trained():
    v = np.load(VECTORS)
    m = IntGru(v["w_ih"], v["w_hh"], v["b_ih"], v["b_hh"], v["w_fc"], v["b_fc"], v["offset"],
               int(v["tx"]), int(v["th"]))
    return m, v["features"], v["labels"]


def window_rules(frames, offset, level, need, pre, length, floor_mode=True, rise=4):
    """Python copy of the controller: returns the frames the engine sees and the trigger frame."""
    cnt, floor = 0, None
    for f, feat in enumerate(frames):
        e = int(np.sum(feat.astype(np.int64) - offset))
        floor = e + rise if floor is None else (e if e < floor else floor + rise)
        if (e - floor if floor_mode else e) > level:
            cnt += 1
            if cnt >= need:
                start = f - min(pre, f, 8)
                assert start + length <= len(frames), "stream too short for a full window"
                return frames[start:start + length], f
        else:
            cnt = 0
    return None, None


def signed(v, bits):
    return v - (1 << bits) if v >> (bits - 1) else v


class Bus:
    def __init__(self, dut):
        self.dut = dut

    async def write(self, addr, data):
        d = self.dut
        d.bus_addr_i.value = addr
        d.bus_wdata_i.value = int(data) & 0xFFFFFFFF
        d.bus_wr_i.value = 1
        await RisingEdge(d.clk_i)
        d.bus_wr_i.value = 0

    async def read(self, addr):
        d = self.dut
        d.bus_addr_i.value = addr
        d.bus_rd_i.value = 1
        await RisingEdge(d.clk_i)
        d.bus_rd_i.value = 0
        await RisingEdge(d.clk_i)
        await ReadOnly()
        v = int(d.bus_rdata_o.value)
        await RisingEdge(d.clk_i)
        return v


async def setup(dut):
    cocotb.start_soon(Clock(dut.clk_i, 976, "ns").start())
    for s in ("rst_ni", "en_i", "bus_wr_i", "bus_rd_i", "bus_addr_i", "bus_wdata_i", "feat_i", "feat_valid_i"):
        getattr(dut, s).value = 0
    await ClockCycles(dut.clk_i, 3)
    dut.rst_ni.value = 1
    await ClockCycles(dut.clk_i, 5)               # reset synchronizer
    return Bus(dut)


async def load_model(bus, m):
    ab, c = pack_image(m)
    for a, w in enumerate(ab[:2048]):
        await bus.write(0x1000 + a, w)
    for a, w in enumerate(ab[2048:]):
        await bus.write(0x1800 + a, w)
    for a, w in enumerate(c):
        await bus.write(0x2000 + a, w)
    off = np.asarray(m.offset, dtype=np.int64)
    for wd in range(4):
        await bus.write(0x0030 + wd, sum(int(off[4 * wd + k]) << (8 * k) for k in range(4)))
    await bus.write(0x0005, m.tx | (m.th << 8))
    return ab, c


@cocotb.test()
async def test_bus_and_sram(dut):
    bus = await setup(dut)
    assert await bus.read(0x0005) == 3 | (12 << 8)
    assert await bus.read(0x0006) == 62 | (6 << 8)
    assert await bus.read(0x0009) == 200 | (2 << 16) | (1 << 20) | (4 << 21)
    await bus.write(0x0006, 50 | (9 << 8))                   # pre is clamped to 6
    assert await bus.read(0x0006) == 50 | (6 << 8)
    rng = np.random.default_rng(3)
    for base in (0x1000, 0x17FF, 0x1800, 0x1FFF, 0x2000, 0x20FF):
        w = int(rng.integers(0, 1 << 32))
        await bus.write(base, w)
        assert await bus.read(base) == w, hex(base)
    dut.en_i.value = 1
    await bus.write(0x2000, 0x12345678)                      # ignored while the GRU is on
    assert await bus.read(0x2000) == 0
    dut.en_i.value = 0
    assert await bus.read(0x2000) != 0x12345678


async def run_window(dut, cfg, background):
    """Feed silence, a test clip and silence, then check the window against the Python rules.
    cfg: None keeps the reset values, else (floor_mode, level, need, pre, length, rise)."""
    m, feats, labels = load_trained()
    bus = await setup(dut)
    await load_model(bus, m)
    clip = int(os.getenv("GRU_CLIP", "3"))
    if cfg is None:
        floor_mode, level, need, pre, length, rise = True, 200, 2, 6, 62, 4
    else:
        floor_mode, level, need, pre, length, rise = cfg
        await bus.write(0x0009, level | (need << 16) | (int(floor_mode) << 20) | (rise << 21))
        await bus.write(0x0006, length | (pre << 8))
    await bus.write(0x0004, 0x3FF)                           # wake on the 10 keywords, margin 0
    stream = np.concatenate([background(8), feats[clip], background(70)])
    seen, trig = window_rules(stream, m.offset, level, need, pre, length, floor_mode, rise)
    assert seen is not None
    st = m.init_state(1)
    for t in range(len(seen)):
        m.step(st, m.x_from_features(seen[t][None]))
    logits = m.logits(st["h"])[0]
    best, margin = decide(logits)
    exp_wake = best < 10
    dut._log.info(f"clip {clip} label {labels[clip]}: trigger at stream frame {trig}, expected best {best} "
                  f"margin {margin} wake {exp_wake}")

    wakes = []

    async def watch():
        while True:
            await RisingEdge(dut.clk_i)
            await ReadOnly()
            if int(dut.wake_o.value):
                wakes.append(1)

    cocotb.start_soon(watch())
    frame = [0]
    windows = []

    async def watch_busy():
        prev = 0
        while True:
            await RisingEdge(dut.clk_i)
            await ReadOnly()
            b = int(dut.busy_o.value)
            if b != prev:
                windows.append((b, frame[0]))
                dut._log.info(f"busy {b} at stream frame {frame[0]}")
            prev = b

    cocotb.start_soon(watch_busy())
    dut.en_i.value = 1
    await ClockCycles(dut.clk_i, 4)
    for f, feat in enumerate(stream):
        frame[0] = f
        dut.feat_i.value = sum(int(v) << (8 * k) for k, v in enumerate(feat))
        dut.feat_valid_i.value = 1
        await RisingEdge(dut.clk_i)
        dut.feat_valid_i.value = 0
        await ClockCycles(dut.clk_i, PERIOD - 1)
    for _ in range(40 * PERIOD):
        await RisingEdge(dut.clk_i)
        if not int(dut.busy_o.value):
            break
    assert not int(dut.busy_o.value), "window did not finish"
    assert windows[:2] == [(1, trig), (0, windows[1][1])] and len(windows) == 2, f"windows {windows}"
    score = []
    for wd in range(6):
        v = await bus.read(0x0050 + wd)
        score += [signed(v & 0xFFFF, 16), signed(v >> 16, 16)]
    assert score == np.clip(logits, -32768, 32767).tolist(), f"scores {score} vs {logits.tolist()}"
    res = await bus.read(0x0056)
    assert (res & 0xF, res >> 16) == (best, margin)
    cnt = await bus.read(0x0057)
    assert (cnt & 0xFFFF, cnt >> 16) == (st["nz_x"], st["nz_h"])
    assert len(wakes) == int(exp_wake), wakes


@cocotb.test()
async def test_window_absolute(dut):
    """Absolute trigger (energy above 0) on flat silence."""
    off = np.asarray(load_trained()[0].offset, dtype=np.uint8)
    await run_window(dut, (False, 0, 2, 4, 62, 0), lambda n: np.tile(off, (n, 1)))


@cocotb.test()
async def test_window_floor_defaults(dut):
    """Reset values: noise-floor trigger on a background at the level of the clip's first frames
    (the quiet part of the recording), fluctuating by up to 6 per channel."""
    _, feats, _ = load_trained()
    base = feats[int(os.getenv("GRU_CLIP", "3"))][:4].astype(np.int64).mean(axis=0).round().astype(np.int64)
    rng = np.random.default_rng(5)
    await run_window(dut, None, lambda n: np.clip(base + rng.integers(-6, 7, (n, 16)), 0, 255).astype(np.uint8))


def main():
    sim = os.getenv("SIM", "icarus")
    rtl = HERE / "../../../rtl"
    pdk = Path(os.getenv("PDK_ROOT", "/foss/pdks")) / os.getenv("PDK", "ihp-sg13g2")
    v = pdk / "libs.ref/sg13g2_sram/verilog"
    srcs = [rtl / "dw_gru_core.sv", rtl / "dw_gru_top.sv"] + [
        v / f"RM_IHPSG13_1P_{n}_c2_bm_bist.v" for n in ("2048x32", "256x32", "64x64")] + [
        v / "RM_IHPSG13_1P_core_behavioral_bm_bist.v"]
    bd = HERE / "sim_build" / "dw_gru_top"
    runner = get_runner(sim)
    runner.build(sources=srcs, hdl_toplevel="dw_gru_top", always=True, defines={"FUNCTIONAL": 1},
                 build_args=["-g2012"] if sim == "icarus" else ["--timing"],
                 build_dir=bd, timescale=("1ns", "1ps"))
    runner.test(hdl_toplevel="dw_gru_top", test_module="test_dw_gru_top", test_dir=HERE, build_dir=bd)


if __name__ == "__main__":
    main()

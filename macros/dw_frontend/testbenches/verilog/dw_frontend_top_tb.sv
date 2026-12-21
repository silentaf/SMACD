// SPDX-FileCopyrightText: 2026 Aman Gupta
// SPDX-License-Identifier: Apache-2.0
// Description: SystemVerilog smoke test of dw_frontend_top (make sim-rtl-verilog).
// Streams pseudo-random PDM bits and checks that frame pulses arrive every 64 x 256 clocks.
// The bit-exact checks against the golden model are in the cocotb testbench.

`timescale 1ns / 1ps
`default_nettype none

module dw_frontend_top_tb;

  localparam real CLK_PERIOD_NS = 1.0e9 / `CLK_FREQ_DEFAULT;
  localparam int  FRAME_CYCLES  = 64 * 256;

  logic       clk = 1'b0, rst_n = 1'b0, pdm = 1'b0;
  logic       miso, irq, frame, mic_clk_en;
  logic [7:0] dbg;
  logic [15:0] lfsr = 16'hACE1;

  dw_frontend_top dut (
    .clk_i(clk), .rst_ni(rst_n), .pdm_i(pdm), .test_mode_i(1'b0),
    .spi_sck_i(1'b0), .spi_cs_ni(1'b1), .spi_mosi_i(1'b0), .spi_miso_o(miso),
    .irq_o(irq), .frame_o(frame), .mic_clk_en_o(mic_clk_en), .dbg_o(dbg),
    .feat_o(), .feat_valid_o(), .gru_en_o(), .wake_i(1'b0), .wake_pend_o(), .gru_busy_i(1'b0),
    .ext_wr_o(), .ext_rd_o(), .ext_addr_o(), .ext_wdata_o(), .ext_rdata_i(32'd0)
  );

  always #(CLK_PERIOD_NS / 2) clk = ~clk;

  always @(posedge clk) begin
    lfsr <= {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
    pdm  <= lfsr[0];
  end

  int frames = 0;
  longint last = -1, now = 0;
  always @(posedge clk) begin
    now <= now + 1;
    if (frame) begin
      if (last >= 0 && now - last != FRAME_CYCLES)
        $fatal(1, "FAIL: frame spacing %0d clocks, expected %0d", now - last, FRAME_CYCLES);
      last   <= now;
      frames <= frames + 1;
    end
  end

  initial begin
    $dumpfile("dw_frontend_top_tb.vcd");
    $dumpvars(0, dw_frontend_top_tb);
    repeat (4) @(posedge clk);
    rst_n = 1'b1;
    repeat (3 * FRAME_CYCLES + 100) @(posedge clk);
    if (frames != 3) $fatal(1, "FAIL: %0d frames, expected 3", frames);
    if (mic_clk_en !== 1'b0 || dbg !== 8'd0) $fatal(1, "FAIL: outputs not at reset values");
    $display("PASS: 3 frames at %0d-clock spacing", FRAME_CYCLES);
    $finish;
  end

endmodule

`default_nettype wire

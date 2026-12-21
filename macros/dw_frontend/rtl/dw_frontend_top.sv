// SPDX-FileCopyrightText: 2026 Aman Gupta
// SPDX-License-Identifier: Apache-2.0
// Description: DeltaWake front end: PDM input, CIC, filterbank, log features, SPI registers, and the
// register bus and feature output for the keyword classifier (macros/dw_gru).

`default_nettype none
`ifndef __DW_FRONTEND_TOP__
`define __DW_FRONTEND_TOP__

module dw_frontend_top (
  input  logic       clk_i,         // 1.024 MHz
  input  logic       rst_ni,        // asynchronous assert, synchronous release inside
  input  logic       pdm_i,
  input  logic       test_mode_i,   // 1: PCM samples come from register PCM_IN
  input  logic       spi_sck_i,
  input  logic       spi_cs_ni,
  input  logic       spi_mosi_i,
  output logic       spi_miso_o,
  output logic       irq_o,
  output logic       frame_o,       // one-cycle pulse per frame
  output logic       mic_clk_en_o,
  output logic [7:0] dbg_o,
  // keyword classifier
  output logic [127:0] feat_o,       // final at the feat_valid_o pulse, unchanged until the next frame end
  output logic         feat_valid_o,
  output logic         gru_en_o,
  input  logic         wake_i,
  output logic         wake_pend_o,  // level for the wake pin, cleared through IRQ
  input  logic         gru_busy_i,
  output logic         ext_wr_o,
  output logic         ext_rd_o,
  output logic [15:0]  ext_addr_o,
  output logic [31:0]  ext_wdata_o,
  input  logic [31:0]  ext_rdata_i
);

  // Reset synchronizer
  logic [1:0] rst_s;
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) rst_s <= '0;
    else         rst_s <= {rst_s[0], 1'b1};
  end
  wire rst_sync_n = rst_s[1];

  logic        soft_rst;
  logic        soft_rst_q;
  always_ff @(posedge clk_i) begin
    if (!rst_sync_n) soft_rst_q <= 1'b0;
    else             soft_rst_q <= soft_rst;
  end
  wire dp_rst_n = rst_sync_n && !soft_rst_q;     // datapath reset, registers keep their values

  // PDM input register and test-mode select
  logic pdm_q, test_q;
  always_ff @(posedge clk_i) begin
    pdm_q  <= pdm_i;
    test_q <= test_mode_i;
  end

  // Bus
  logic        wr, rd;
  logic [15:0] addr;
  logic [31:0] wdata, rdata;

  // Configuration and status
  logic               fe_on;
  logic [3:0]         gain, dbg_sel;
  logic [255:0]       coef_b, coef_a1, coef_a2;
  logic signed [15:0] pcm_in, pcm_cic, pcm;
  logic               pcm_in_valid, pcm_cic_valid, pcm_valid;
  logic [127:0]       feat;
  logic               feat_valid;
  /* verilator lint_off UNUSEDSIGNAL */
  logic signed [23:0] y;               // debug bus shows the top byte only
  logic [3:0]         y_ch;
  logic               y_valid;
  logic [15:0]        frame_cnt;       // debug bus shows the low byte only
  /* verilator lint_on UNUSEDSIGNAL */

  dw_spi u_spi (
    .clk_i(clk_i), .rst_ni(rst_sync_n),
    .sck_i(spi_sck_i), .cs_ni(spi_cs_ni), .mosi_i(spi_mosi_i), .miso_o(spi_miso_o),
    .wr_o(wr), .rd_o(rd), .addr_o(addr), .wdata_o(wdata), .rdata_i(rdata)
  );

  dw_regs u_regs (
    .clk_i(clk_i), .rst_ni(rst_sync_n),
    .wr_i(wr), .rd_i(rd), .addr_i(addr), .wdata_i(wdata), .rdata_o(rdata),
    .fe_on_o(fe_on), .soft_rst_o(soft_rst), .mic_clk_en_o(mic_clk_en_o), .gain_o(gain),
    .dbg_sel_o(dbg_sel), .coef_b_o(coef_b), .coef_a1_o(coef_a1), .coef_a2_o(coef_a2),
    .pcm_in_o(pcm_in), .pcm_in_valid_o(pcm_in_valid),
    .feat_i(feat), .feat_valid_i(feat_valid), .frame_cnt_o(frame_cnt), .irq_o(irq_o),
    .gru_en_o(gru_en_o), .wake_i(wake_i), .wake_pend_o(wake_pend_o), .gru_busy_i(gru_busy_i),
    .ext_wr_o(ext_wr_o), .ext_rd_o(ext_rd_o), .ext_rdata_i(ext_rdata_i)
  );

  assign ext_addr_o   = addr;
  assign ext_wdata_o  = wdata;
  assign feat_o       = feat;
  assign feat_valid_o = feat_valid;

  dw_cic u_cic (
    .clk_i(clk_i), .rst_ni(dp_rst_n), .en_i(fe_on && !test_q), .pdm_i(pdm_q), .gain_i(gain),
    .pcm_o(pcm_cic), .pcm_valid_o(pcm_cic_valid)
  );

  assign pcm       = test_q ? pcm_in : pcm_cic;
  assign pcm_valid = test_q ? (pcm_in_valid && fe_on) : pcm_cic_valid;

  dw_feat u_feat (
    .clk_i(clk_i), .rst_ni(dp_rst_n),
    .pcm_i(pcm), .pcm_valid_i(pcm_valid),
    .coef_b_i(coef_b), .coef_a1_i(coef_a1), .coef_a2_i(coef_a2),
    .feat_o(feat), .feat_valid_o(feat_valid),
    .y_o(y), .y_ch_o(y_ch), .y_valid_o(y_valid)
  );

  assign frame_o = feat_valid;

  // Debug bus
  always_comb begin
    case (dbg_sel)
      4'd1:    dbg_o = pcm[15:8];
      4'd2:    dbg_o = pcm[7:0];
      4'd3:    dbg_o = {pcm_valid, feat_valid, y_valid, 1'b0, y_ch};
      4'd4:    dbg_o = y[23:16];
      4'd5:    dbg_o = frame_cnt[7:0];
      default: dbg_o = 8'd0;
    endcase
  end

endmodule // dw_frontend_top

`endif
`default_nettype wire

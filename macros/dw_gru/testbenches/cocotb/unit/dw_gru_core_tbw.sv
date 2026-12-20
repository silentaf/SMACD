// SPDX-FileCopyrightText: 2026 Aman Gupta
// SPDX-License-Identifier: Apache-2.0
// Description: Test wrapper of dw_gru_core with behavioural memories (one cycle read latency, like
// the IHP SRAM macros). The testbench loads the memories through the ld_* port.

`default_nettype none

module dw_gru_core_tbw (
  input  logic         clk_i,
  input  logic         rst_ni,
  input  logic         cmd_valid_i,
  input  logic [1:0]   cmd_i,
  output logic         busy_o,
  output logic         done_o,
  input  logic [127:0] x_i,
  input  logic [7:0]   tx_i,
  input  logic [7:0]   th_i,
  output logic [191:0] score_o,
  output logic [3:0]   best_o,
  output logic [15:0]  margin_o,
  output logic [511:0] h_o,
  output logic [15:0]  nz_x_o,
  output logic [15:0]  nz_h_o,
  // memory load: sel 0 = weights (4096 words), 1 = output layer (256 words)
  input  logic         ld_we_i,
  input  logic         ld_sel_i,
  input  logic [11:0]  ld_addr_i,
  input  logic [31:0]  ld_data_i,
  output logic [31:0]  wm_reads_o     // weight-memory reads since reset
);
  logic [31:0] wm [4096];
  logic [31:0] cm [256];
  logic [63:0] mm [64];

  logic        wm_re, cm_re, mm_re, mm_we;
  logic [11:0] wm_addr;
  logic [7:0]  cm_addr;
  logic [5:0]  mm_addr;
  logic [31:0] wm_rdata, cm_rdata;
  logic [63:0] mm_wdata, mm_bm, mm_rdata;

  dw_gru_core dut (
    .clk_i, .rst_ni, .cmd_valid_i, .cmd_i, .busy_o, .done_o, .x_i, .tx_i, .th_i,
    .wm_re_o(wm_re), .wm_addr_o(wm_addr), .wm_rdata_i(wm_rdata),
    .cm_re_o(cm_re), .cm_addr_o(cm_addr), .cm_rdata_i(cm_rdata),
    .mm_re_o(mm_re), .mm_we_o(mm_we), .mm_addr_o(mm_addr), .mm_wdata_o(mm_wdata), .mm_bm_o(mm_bm),
    .mm_rdata_i(mm_rdata),
    .score_o, .best_o, .margin_o, .h_o, .nz_x_o, .nz_h_o
  );

  always_ff @(posedge clk_i) begin
    if (ld_we_i && !ld_sel_i) wm[ld_addr_i] <= ld_data_i;
    if (ld_we_i &&  ld_sel_i) cm[ld_addr_i[7:0]] <= ld_data_i;
    if (wm_re) wm_rdata <= wm[wm_addr];
    if (cm_re) cm_rdata <= cm[cm_addr];
    if (mm_re) mm_rdata <= mm[mm_addr];
    if (mm_we) mm[mm_addr] <= (mm_wdata & mm_bm) | (mm[mm_addr] & ~mm_bm);
  end

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni)    wm_reads_o <= '0;
    else if (wm_re) wm_reads_o <= wm_reads_o + 1;
  end
endmodule

`default_nettype wire

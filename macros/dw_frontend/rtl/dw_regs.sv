// SPDX-FileCopyrightText: 2026 Aman Gupta
// SPDX-License-Identifier: Apache-2.0
// Description: Tier 0 register file (doc/deltawake_architecture.md, register map).
// Reads are registered: rdata_o is valid the cycle after rd_i. Reads have no side effects.

`default_nettype none
`ifndef __DW_REGS__
`define __DW_REGS__

`include "dw_defaults.svh"

module dw_regs #(
  parameter int unsigned NCH = 16
)(
  input  logic               clk_i,
  input  logic               rst_ni,
  // bus from dw_spi
  input  logic               wr_i,
  input  logic               rd_i,
  input  logic [15:0]        addr_i,
  input  logic [31:0]        wdata_i,
  output logic [31:0]        rdata_o,
  // configuration
  output logic               fe_on_o,
  output logic               soft_rst_o,     // one-cycle pulse
  output logic               mic_clk_en_o,
  output logic [3:0]         gain_o,
  output logic [3:0]         dbg_sel_o,
  output logic [NCH*16-1:0]  coef_b_o,
  output logic [NCH*16-1:0]  coef_a1_o,
  output logic [NCH*16-1:0]  coef_a2_o,
  output logic signed [15:0] pcm_in_o,       // test mode samples
  output logic               pcm_in_valid_o,
  // status
  input  logic [NCH*8-1:0]   feat_i,
  input  logic               feat_valid_i,
  output logic [15:0]        frame_cnt_o,
  output logic               irq_o
);

  localparam logic [31:0] ID = 32'h4457_0001;

  logic [31:0] ctrl_q;
  logic [1:0]  irq_en_q, irq_pend_q;

  assign fe_on_o      = ctrl_q[0];
  assign mic_clk_en_o = ctrl_q[3];
  assign gain_o       = ctrl_q[7:4];
  assign irq_o        = |(irq_en_q & irq_pend_q);

  wire in_coef  = (addr_i >= 16'h0010) && (addr_i <= 16'h002F);
  /* verilator lint_off UNUSEDSIGNAL */
  wire [15:0] coef_word = addr_i - 16'h0010;   // only bits 4:0 are used inside the range
  /* verilator lint_on UNUSEDSIGNAL */
  wire [3:0]  coef_ch   = coef_word[4:1];

  always_ff @(posedge clk_i) begin
    if (!rst_ni) begin
      ctrl_q         <= 32'h0000_0001;       // front end on, gain 0
      irq_en_q       <= '0;
      irq_pend_q     <= '0;
      dbg_sel_o      <= '0;
      coef_b_o       <= `DW_COEF_B_DEFAULT;
      coef_a1_o      <= `DW_COEF_A1_DEFAULT;
      coef_a2_o      <= `DW_COEF_A2_DEFAULT;
      pcm_in_o       <= '0;
      pcm_in_valid_o <= 1'b0;
      soft_rst_o     <= 1'b0;
      frame_cnt_o    <= '0;
      rdata_o        <= '0;
    end else begin
      soft_rst_o     <= 1'b0;
      pcm_in_valid_o <= 1'b0;
      if (feat_valid_i) begin
        frame_cnt_o   <= frame_cnt_o + 16'd1;
        irq_pend_q[0] <= 1'b1;
      end
      if (wr_i) begin
        if (addr_i == 16'h0001) begin
          ctrl_q     <= wdata_i & 32'h0000_01FB;   // bit 2 is the self-clearing soft reset
          soft_rst_o <= wdata_i[2];
        end
        if (addr_i == 16'h0003) begin
          irq_en_q   <= wdata_i[1:0];
          irq_pend_q <= irq_pend_q & ~wdata_i[17:16] | (feat_valid_i ? 2'b01 : 2'b00);
        end
        if (addr_i == 16'h0007) dbg_sel_o <= wdata_i[3:0];
        if (addr_i == 16'h0008) begin
          pcm_in_o       <= wdata_i[15:0];
          pcm_in_valid_o <= 1'b1;
        end
        if (in_coef) begin
          if (!coef_word[0]) begin
            coef_b_o [16*coef_ch +: 16] <= wdata_i[15:0];
            coef_a1_o[16*coef_ch +: 16] <= wdata_i[31:16];
          end else begin
            coef_a2_o[16*coef_ch +: 16] <= wdata_i[15:0];
          end
        end
      end
      if (rd_i) begin
        rdata_o <= '0;
        case (addr_i)
          16'h0000: rdata_o <= ID;
          16'h0001: rdata_o <= ctrl_q;
          16'h0002: rdata_o <= {13'd0, 1'b0, irq_pend_q, frame_cnt_o};
          16'h0003: rdata_o <= {14'd0, irq_pend_q, 14'd0, irq_en_q};
          16'h0007: rdata_o <= {28'd0, dbg_sel_o};
          16'h0040: rdata_o <= feat_i[31:0];
          16'h0041: rdata_o <= feat_i[63:32];
          16'h0042: rdata_o <= feat_i[95:64];
          16'h0043: rdata_o <= feat_i[127:96];
          default: begin
            if (in_coef) begin
              rdata_o <= coef_word[0] ? {16'd0, coef_a2_o[16*coef_ch +: 16]}
                                      : {coef_a1_o[16*coef_ch +: 16], coef_b_o[16*coef_ch +: 16]};
            end
          end
        endcase
      end
    end
  end

endmodule // dw_regs

`endif
`default_nettype wire

// SPDX-FileCopyrightText: 2026 Aman Gupta
// SPDX-License-Identifier: Apache-2.0
// Description: Time-shared 16-channel IIR band-pass filterbank, frame energy and log2 features.
// Bit-exact with model/dwmodel/filterbank.py (iir_bank) and features.py (frame_energy, log2_q53):
//   U = (x[n] - x[n-2]) << 6
//   acc = b*U - a1*y1 - a2*y2 + r,  y = sat24(acc >>> 14),  r = acc & 0x3FFF
//   e_c = sum |y_c| over 256 samples, feature = 8*p + 3 bits below the leading one.
// One multiplier, 3 cycles per channel: 48 of the 64 cycles between PCM samples.

`default_nettype none
`ifndef __DW_FEAT__
`define __DW_FEAT__

module dw_feat #(
  parameter int unsigned NCH  = 16,
  parameter int unsigned GB   = 6,    // guard bits
  parameter int unsigned F    = 14,   // coefficient fraction bits
  parameter int unsigned SW   = 24,   // state width
  parameter int unsigned LOGL = 8     // log2(frame length)
)(
  input  logic                   clk_i,
  input  logic                   rst_ni,
  input  logic signed [15:0]     pcm_i,
  input  logic                   pcm_valid_i,
  input  logic [NCH*16-1:0]      coef_b_i,     // channel c in bits [16c+15:16c], Q2.14
  input  logic [NCH*16-1:0]      coef_a1_i,
  input  logic [NCH*16-1:0]      coef_a2_i,
  output logic [NCH*8-1:0]       feat_o,       // latest features, channel c in [8c+7:8c]
  output logic                   feat_valid_o, // one-cycle pulse when a new frame is complete
  output logic signed [SW-1:0]   y_o,          // debug: filter output
  output logic [3:0]             y_ch_o,
  output logic                   y_valid_o
);

  localparam int unsigned AW = 44;            // accumulator width, sum of 3 products of 16x24 bits plus margin

  // ---------------- state ----------------
  logic signed [SW-1:0] y1_q [NCH];
  logic signed [SW-1:0] y2_q [NCH];
  logic        [F-1:0]  res_q [NCH];
  logic        [31:0]   e_q   [NCH];
  logic signed [15:0]   xm1_q, xm2_q;
  logic signed [23:0]   u_q;                  // U = (x - x[n-2]) << GB, 17 + 6 bits
  logic [LOGL-1:0]      sample_q;             // sample index inside the frame
  logic [3:0]           ch_q;
  logic [1:0]           step_q;
  logic                 busy_q;
  logic signed [AW-1:0] acc_q;

  // ---------------- datapath ----------------
  logic signed [15:0]   coef;
  logic signed [SW-1:0] operand;
  logic signed [AW-1:0] prod;
  logic signed [AW-1:0] acc_d;

  always_comb begin
    case (step_q)
      2'd0:    begin coef = $signed(coef_b_i [16*ch_q +: 16]); operand = SW'(u_q);   end
      2'd1:    begin coef = $signed(coef_a1_i[16*ch_q +: 16]); operand = y1_q[ch_q]; end
      default: begin coef = $signed(coef_a2_i[16*ch_q +: 16]); operand = y2_q[ch_q]; end
    endcase
    prod = $signed({{(AW-16){coef[15]}}, coef}) * $signed({{(AW-SW){operand[SW-1]}}, operand});
    case (step_q)
      2'd0:    acc_d = prod + $signed({{(AW-F){1'b0}}, res_q[ch_q]});
      default: acc_d = acc_q - prod;
    endcase
  end

  // Output of the last step: shift, saturate, residual
  logic signed [AW-1:0] shifted;
  logic signed [SW-1:0] y_new;
  assign shifted = acc_d >>> F;
  always_comb begin
    if (shifted > $signed(AW'((1 << (SW-1)) - 1)))   y_new = SW'((1 << (SW-1)) - 1);
    else if (shifted < -$signed(AW'(1 << (SW-1))))   y_new = SW'(-(1 << (SW-1)));
    else                                              y_new = shifted[SW-1:0];
  end

  // Energy and log2 of the channel being finished
  logic signed [31:0] y32;
  logic [31:0] mag;
  logic [31:0] e_new;
  logic [7:0]  log_new;
  assign y32   = {{(32-SW){y_new[SW-1]}}, y_new};
  assign mag   = y32[31] ? 32'(-y32) : 32'(y32);
  assign e_new = e_q[ch_q] + mag;

  always_comb begin
    logic [4:0]  p;
    logic [2:0]  mant;
    p = '0;
    for (int i = 0; i < 32; i++) begin
      if (e_new[i]) p = 5'(i);
    end
    mant = 3'({e_new, 3'b000} >> p);       // bits p-1..p-3 of e_new, zeros below bit 0
    log_new = (e_new == 0) ? 8'd0 : {p, mant};
  end

  wire last_step   = busy_q && (step_q == 2'd2);
  wire frame_end   = (sample_q == {LOGL{1'b1}});

  // ---------------- control ----------------
  always_ff @(posedge clk_i) begin
    if (!rst_ni) begin
      busy_q   <= 1'b0;
      ch_q     <= '0;
      step_q   <= '0;
      acc_q    <= '0;
      u_q      <= '0;
      xm1_q    <= '0;
      xm2_q    <= '0;
      sample_q <= '0;
      feat_o   <= '0;
      feat_valid_o <= 1'b0;
      y_valid_o    <= 1'b0;
      y_o      <= '0;
      y_ch_o   <= '0;
      for (int c = 0; c < NCH; c++) begin
        y1_q[c] <= '0; y2_q[c] <= '0; res_q[c] <= '0; e_q[c] <= '0;
      end
    end else begin
      feat_valid_o <= 1'b0;
      y_valid_o    <= 1'b0;
      if (pcm_valid_i && !busy_q) begin
        // new sample: shared numerator, then shift the input history
        u_q    <= ({{8{pcm_i[15]}}, pcm_i} - {{8{xm2_q[15]}}, xm2_q}) <<< GB;
        xm2_q  <= xm1_q;
        xm1_q  <= pcm_i;
        busy_q <= 1'b1;
        ch_q   <= '0;
        step_q <= '0;
      end else if (busy_q) begin
        acc_q <= acc_d;
        if (!last_step) begin
          step_q <= step_q + 1'b1;
        end else begin
          step_q     <= '0;
          y2_q[ch_q] <= y1_q[ch_q];
          y1_q[ch_q] <= y_new;
          res_q[ch_q] <= acc_d[F-1:0];
          y_o        <= y_new;
          y_ch_o     <= ch_q;
          y_valid_o  <= 1'b1;
          if (frame_end) begin
            e_q[ch_q] <= '0;
            feat_o[8*ch_q +: 8] <= log_new;
          end else begin
            e_q[ch_q] <= e_new;
          end
          if (ch_q == 4'(NCH-1)) begin
            busy_q   <= 1'b0;
            sample_q <= sample_q + 1'b1;
            feat_valid_o <= frame_end;
          end else begin
            ch_q <= ch_q + 1'b1;
          end
        end
      end
    end
  end

endmodule // dw_feat

`endif
`default_nettype wire

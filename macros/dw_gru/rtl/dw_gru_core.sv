// SPDX-FileCopyrightText: 2026 Aman Gupta
// SPDX-License-Identifier: Apache-2.0
// Description: Delta-GRU engine, bit-exact with model/dwmodel/gru_int.py (IntGru.init_state, step,
// logits, decide).
//
// Commands (cmd_i, accepted when cmd_valid_i is high and busy_o is low):
//   CMD_RESET  utterance reset: xr = h = hr = 0, M from the biases (96 weight-memory reads)
//   CMD_STEP   one frame with the inputs x_i (feature minus offset, int8 Q2.5)
//   CMD_DECIDE output layer, argmax and margin
// done_o pulses for one cycle when a command finishes.
//
// Step order: for each of the 48 words of a weight column (4 outputs of one gate), all 80 columns
// (16 inputs, then 64 hidden units) are scanned at one column per cycle. Only a column whose delta
// passes the threshold reads its word and does 4 multiply-accumulates, so a skipped delta skips
// its SRAM reads. The four accumulated outputs then update their M fields. After all 48 words,
// the units are updated one by one: r, z, n, the new h, and the references hr and xr.
//
// Memories, all with one cycle of read latency:
//   weight memory (SRAM A and B as one 4096 x 32 space), layout in model/dwmodel/weights_image.py
//   output-layer memory (SRAM C, 256 x 32)
//   pre-activation memory, 64 words x 64 bits, word u = {M_nh, M_nx, M_z, M_r} of unit u,
//   written with a bit mask (1 = write this bit)

`ifndef __DW_GRU_CORE__
`define __DW_GRU_CORE__

`default_nettype none

module dw_gru_core #(
  parameter int NI = 16,              // inputs
  parameter int NH = 64,              // hidden units
  parameter int NC = 12               // classes
) (
  input  logic                 clk_i,
  input  logic                 rst_ni,

  input  logic                 cmd_valid_i,
  input  logic [1:0]           cmd_i,
  output logic                 busy_o,
  output logic                 done_o,

  input  logic [NI*8-1:0]      x_i,       // byte j = input j, sampled with CMD_STEP
  input  logic [7:0]           tx_i,      // input delta threshold
  input  logic [7:0]           th_i,      // hidden delta threshold

  output logic                 wm_re_o,
  output logic [11:0]          wm_addr_o,
  input  logic [31:0]          wm_rdata_i,

  output logic                 cm_re_o,
  output logic [7:0]           cm_addr_o,
  input  logic [31:0]          cm_rdata_i,

  output logic                 mm_re_o,
  output logic                 mm_we_o,
  output logic [5:0]           mm_addr_o,
  output logic [63:0]          mm_wdata_o,
  output logic [63:0]          mm_bm_o,
  input  logic [63:0]          mm_rdata_i,

  output logic [NC*16-1:0]     score_o,   // logits saturated to int16, 2 per class index
  output logic [3:0]           best_o,
  output logic [15:0]          margin_o,
  output logic [NH*8-1:0]      h_o,       // hidden state, byte u = unit u
  output logic [15:0]          nz_x_o,    // non-zero input deltas since the last reset
  output logic [15:0]          nz_h_o     // non-zero hidden deltas since the last reset
);

  localparam logic [1:0] CMD_RESET = 2'd0, CMD_STEP = 2'd1, CMD_DECIDE = 2'd2;
  localparam int NCOL     = NI + NH;          // 80 weight columns
  localparam int COLW     = 3 * NH / 4;       // 48 words per column
  localparam int BIAS_IH  = NCOL * COLW;      // 3840
  localparam int BIAS_HH  = BIAS_IH + COLW;   // 3888
  localparam int FC_BIAS  = NC * NH / 4;      // 192
  localparam int AW       = 24;               // accumulator width

  typedef enum logic [4:0] {
    S_IDLE,
    S_INIT_A, S_INIT_B, S_INIT_C, S_INIT_W,
    S_SCAN, S_DRAIN, S_M_RD, S_M_WR,
    S_U_RD, S_U_CALC,
    S_FC_SCAN, S_FC_BIAS, S_FC_STORE, S_ARG, S_MARGIN, S_DONE
  } state_t;

  state_t state_q;

  // ---------------------------------------------------------------- state registers
  logic signed [7:0] x_q  [NI];
  logic signed [7:0] xr_q [NI];
  logic signed [7:0] h_q  [NH];
  logic signed [7:0] hr_q [NH];

  logic [5:0]  w_q;          // weight word inside a column (0..47), or output-layer word (0..15)
  logic [6:0]  col_q;        // column (0..79)
  logic [5:0]  u_q;          // unit (0..63)
  logic [1:0]  k_q;          // element inside a word (0..3)
  logic [3:0]  c_q;          // class (0..11)

  logic signed [AW-1:0] accx_q [4];   // input contributions, Q.13
  logic signed [AW-1:0] acch_q [4];   // hidden contributions, Q.13
  logic signed [AW-1:0] fc_acc_q;
  logic signed [AW-1:0] logit_q [NC];

  logic        p_valid_q;    // a weight word arrives this cycle
  logic        p_isx_q;      // ... for an input column
  logic signed [8:0] p_delta_q;
  logic [3:0]  p_w_q;        // output-layer word that arrives this cycle

  logic [31:0] bih_q, bhh_q;

  logic [3:0]  best_q;
  logic signed [AW-1:0] best_v_q, second_v_q;
  logic        second_ok_q;  // second_v_q holds a value
  logic [15:0] margin_q;
  logic signed [AW:0] margin_full;
  assign margin_full = (AW+1)'(best_v_q) - (AW+1)'(second_v_q);
  logic [15:0] nz_x_q, nz_h_q;

  // ---------------------------------------------------------------- helpers
  function automatic logic signed [7:0] byte_of(input logic [31:0] w, input logic [1:0] k);
    byte_of = w[8*k +: 8];
  endfunction

  function automatic logic signed [8:0] thresh(input logic signed [8:0] d, input logic [7:0] t);
    logic [8:0] mag;
    mag = d[8] ? 9'(-d) : 9'(d);
    thresh = (mag > {1'b0, t}) ? d : 9'sd0;
  endfunction

  function automatic logic signed [15:0] sat16(input logic signed [AW:0] v);
    if (v > 32767)       sat16 = 16'sd32767;
    else if (v < -32768) sat16 = -16'sd32768;
    else                 sat16 = v[15:0];
  endfunction

  // rnd(v, 3) of an accumulator
  function automatic logic signed [AW-1:0] rnd3(input logic signed [AW:0] v);
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [AW:0] t;    // the top bit is a copy of the sign after the shift
    /* verilator lint_on UNUSEDSIGNAL */
    t = (v + 4) >>> 3;
    rnd3 = t[AW-1:0];
  endfunction

  // ---------------------------------------------------------------- delta of the scanned column
  logic signed [8:0] dsel;
  logic              col_isx;
  always_comb begin
    col_isx = (col_q < 7'(NI));
    if (col_isx) dsel = thresh(9'(x_q[col_q[3:0]]) - 9'(xr_q[col_q[3:0]]), tx_i);
    else         dsel = thresh(9'(h_q[6'(col_q - 7'(NI))]) - 9'(hr_q[6'(col_q - 7'(NI))]), th_i);
  end

  // ---------------------------------------------------------------- unit update datapath
  logic signed [15:0] m_r, m_z, m_nx, m_nh;
  logic signed [13:0] r_g, z_g;                 // 0..4096
  logic signed [31:0] n_pre;
  logic signed [11:0] n_g;                      // -1024..1024
  logic signed [27:0] h_pre;
  logic signed [7:0]  h_new;
  /* verilator lint_off UNUSEDSIGNAL */
  logic signed [8:0]  dh_u, dx_u;     // hr + dh and xr + dx stay in int8 range, bit 8 is not needed
  /* verilator lint_on UNUSEDSIGNAL */
  always_comb begin
    m_r  = mm_rdata_i[15:0];
    m_z  = mm_rdata_i[31:16];
    m_nx = mm_rdata_i[47:32];
    m_nh = mm_rdata_i[63:48];
    r_g  = (17'(m_r) + 2048 < 0) ? 14'sd0 : (17'(m_r) + 2048 > 4096) ? 14'sd4096 : 14'(17'(m_r) + 2048);
    z_g  = (17'(m_z) + 2048 < 0) ? 14'sd0 : (17'(m_z) + 2048 > 4096) ? 14'sd4096 : 14'(17'(m_z) + 2048);
    n_pre = ((32'(m_nx) <<< 12) + 32'(r_g) * 32'(m_nh) + 32'sd2048) >>> 12;
    n_g   = (n_pre > 1024) ? 12'sd1024 : (n_pre < -1024) ? -12'sd1024 : 12'(n_pre);
    h_pre = ((28'(n_g) <<< 12) + 28'(z_g) * ((28'(h_q[u_q]) <<< 3) - 28'(n_g)) + 28'sd16384) >>> 15;
    h_new = (h_pre > 127) ? 8'sd127 : (h_pre < -128) ? -8'sd128 : 8'(h_pre);
    dh_u  = thresh(9'(h_q[u_q]) - 9'(hr_q[u_q]), th_i);
    dx_u  = thresh(9'(x_q[u_q[3:0]]) - 9'(xr_q[u_q[3:0]]), tx_i);
  end

  // ---------------------------------------------------------------- M field update
  logic [1:0]  gate;                            // gate of the current word: 0 r, 1 z, 2 n
  logic signed [15:0] m_old_a, m_old_b, m_new_a, m_new_b;
  assign gate = (w_q < 6'(NH / 4)) ? 2'd0 : (w_q < 6'(NH / 2)) ? 2'd1 : 2'd2;
  always_comb begin
    m_old_a = (gate == 2'd0) ? mm_rdata_i[15:0] : (gate == 2'd1) ? mm_rdata_i[31:16] : mm_rdata_i[47:32];
    m_old_b = mm_rdata_i[63:48];
    if (gate == 2'd2) begin
      m_new_a = sat16((AW+1)'(m_old_a) + (AW+1)'(rnd3((AW+1)'(accx_q[k_q]))));
      m_new_b = sat16((AW+1)'(m_old_b) + (AW+1)'(rnd3((AW+1)'(acch_q[k_q]))));
    end else begin
      m_new_a = sat16((AW+1)'(m_old_a) + (AW+1)'(rnd3((AW+1)'(accx_q[k_q]) + (AW+1)'(acch_q[k_q]))));
      m_new_b = m_old_b;
    end
  end

  // ---------------------------------------------------------------- output-layer dot product
  logic signed [AW-1:0] fc_dot;
  always_comb begin
    fc_dot = '0;
    for (int k = 0; k < 4; k++)
      fc_dot += AW'(byte_of(cm_rdata_i, 2'(k))) * AW'(h_q[{p_w_q, 2'(k)}]);
  end

  // ---------------------------------------------------------------- memory ports
  always_comb begin
    wm_re_o    = 1'b0;
    wm_addr_o  = '0;
    cm_re_o    = 1'b0;
    cm_addr_o  = '0;
    mm_re_o    = 1'b0;
    mm_we_o    = 1'b0;
    mm_addr_o  = '0;
    mm_wdata_o = '0;
    mm_bm_o    = '0;
    unique case (state_q)
      S_INIT_A: begin wm_re_o = 1'b1; wm_addr_o = 12'(BIAS_IH) + 12'(w_q); end
      S_INIT_B: begin wm_re_o = 1'b1; wm_addr_o = 12'(BIAS_HH) + 12'(w_q); end
      S_INIT_W: begin
        mm_we_o   = 1'b1;
        mm_addr_o = {w_q[3:0], k_q};
        unique case (gate)
          2'd0: begin
            mm_wdata_o[15:0]  = (16'(byte_of(bih_q, k_q)) + 16'(byte_of(bhh_q, k_q))) <<< 4;
            mm_bm_o[15:0]     = '1;
          end
          2'd1: begin
            mm_wdata_o[31:16] = (16'(byte_of(bih_q, k_q)) + 16'(byte_of(bhh_q, k_q))) <<< 4;
            mm_bm_o[31:16]    = '1;
          end
          default: begin
            mm_wdata_o[47:32] = 16'(byte_of(bih_q, k_q)) <<< 4;
            mm_wdata_o[63:48] = 16'(byte_of(bhh_q, k_q)) <<< 4;
            mm_bm_o[63:32]    = '1;
          end
        endcase
      end
      S_SCAN: if (dsel != 0) begin
        wm_re_o   = 1'b1;
        wm_addr_o = 12'(col_q) * 12'(COLW) + 12'(w_q);
      end
      S_M_RD: begin mm_re_o = 1'b1; mm_addr_o = {w_q[3:0], k_q}; end
      S_M_WR: begin
        mm_we_o   = 1'b1;
        mm_addr_o = {w_q[3:0], k_q};
        unique case (gate)
          2'd0:    begin mm_wdata_o[15:0]  = m_new_a; mm_bm_o[15:0]  = '1; end
          2'd1:    begin mm_wdata_o[31:16] = m_new_a; mm_bm_o[31:16] = '1; end
          default: begin
            mm_wdata_o[47:32] = m_new_a;
            mm_wdata_o[63:48] = m_new_b;
            mm_bm_o[63:32]    = '1;
          end
        endcase
      end
      S_U_RD:    begin mm_re_o = 1'b1; mm_addr_o = u_q; end
      S_FC_SCAN: begin cm_re_o = 1'b1; cm_addr_o = {c_q, w_q[3:0]}; end
      S_FC_BIAS: begin cm_re_o = 1'b1; cm_addr_o = 8'(FC_BIAS) + 8'(c_q[3:2]); end
      default: ;
    endcase
  end

  // ---------------------------------------------------------------- sequencer
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      state_q     <= S_IDLE;
      w_q         <= '0;
      col_q       <= '0;
      u_q         <= '0;
      k_q         <= '0;
      c_q         <= '0;
      p_valid_q   <= 1'b0;
      p_isx_q     <= 1'b0;
      p_delta_q   <= '0;
      p_w_q       <= '0;
      bih_q       <= '0;
      bhh_q       <= '0;
      fc_acc_q    <= '0;
      best_q      <= '0;
      best_v_q    <= '0;
      second_v_q  <= '0;
      second_ok_q <= 1'b0;
      margin_q    <= '0;
      nz_x_q      <= '0;
      nz_h_q      <= '0;
      for (int k = 0; k < 4; k++) begin accx_q[k] <= '0; acch_q[k] <= '0; end
      for (int j = 0; j < NI; j++) begin x_q[j] <= '0; xr_q[j] <= '0; end
      for (int u = 0; u < NH; u++) begin h_q[u] <= '0; hr_q[u] <= '0; end
      for (int c = 0; c < NC; c++) logit_q[c] <= '0;
    end else begin
      unique case (state_q)
        S_IDLE: if (cmd_valid_i) begin
          w_q <= '0; col_q <= '0; u_q <= '0; k_q <= '0; c_q <= '0;
          unique case (cmd_i)
            CMD_RESET: begin
              for (int j = 0; j < NI; j++) xr_q[j] <= '0;
              for (int u = 0; u < NH; u++) begin h_q[u] <= '0; hr_q[u] <= '0; end
              nz_x_q  <= '0;
              nz_h_q  <= '0;
              state_q <= S_INIT_A;
            end
            CMD_STEP: begin
              for (int j = 0; j < NI; j++) x_q[j] <= x_i[8*j +: 8];
              for (int k = 0; k < 4; k++) begin accx_q[k] <= '0; acch_q[k] <= '0; end
              state_q <= S_SCAN;
            end
            CMD_DECIDE: begin
              fc_acc_q  <= '0;
              p_valid_q <= 1'b0;
              state_q   <= S_FC_SCAN;
            end
            default: ;
          endcase
        end

        // ---- utterance reset: M from the biases
        S_INIT_A: state_q <= S_INIT_B;
        S_INIT_B: begin bih_q <= wm_rdata_i; state_q <= S_INIT_C; end
        S_INIT_C: begin bhh_q <= wm_rdata_i; k_q <= '0; state_q <= S_INIT_W; end
        S_INIT_W: begin
          k_q <= k_q + 1'b1;
          if (k_q == 2'd3) begin
            if (w_q == 6'(COLW - 1)) state_q <= S_DONE;
            else begin w_q <= w_q + 1'b1; state_q <= S_INIT_A; end
          end
        end

        // ---- step: scan the columns of word w_q
        S_SCAN, S_DRAIN: begin
          if (p_valid_q) begin
            for (int k = 0; k < 4; k++) begin
              if (p_isx_q) accx_q[k] <= accx_q[k] + (AW'(byte_of(wm_rdata_i, 2'(k))) * AW'(p_delta_q) <<< 2);
              else         acch_q[k] <= acch_q[k] + AW'(byte_of(wm_rdata_i, 2'(k))) * AW'(p_delta_q);
            end
          end
          if (state_q == S_SCAN) begin
            p_valid_q <= (dsel != 0);
            p_isx_q   <= col_isx;
            p_delta_q <= dsel;
            if (w_q == '0 && dsel != 0) begin     // count each non-zero delta once per frame
              if (col_isx) nz_x_q <= nz_x_q + 1'b1;
              else         nz_h_q <= nz_h_q + 1'b1;
            end
            if (col_q == 7'(NCOL - 1)) state_q <= S_DRAIN;
            else col_q <= col_q + 1'b1;
          end else begin
            p_valid_q <= 1'b0;
            k_q       <= '0;
            state_q   <= S_M_RD;
          end
        end
        S_M_RD: state_q <= S_M_WR;
        S_M_WR: begin
          k_q <= k_q + 1'b1;
          if (k_q == 2'd3) begin
            for (int k = 0; k < 4; k++) begin accx_q[k] <= '0; acch_q[k] <= '0; end
            col_q <= '0;
            if (w_q == 6'(COLW - 1)) begin u_q <= '0; state_q <= S_U_RD; end
            else begin w_q <= w_q + 1'b1; state_q <= S_SCAN; end
          end else state_q <= S_M_RD;
        end

        // ---- step: unit updates
        S_U_RD: state_q <= S_U_CALC;
        S_U_CALC: begin
          hr_q[u_q] <= hr_q[u_q] + 8'(dh_u);
          h_q[u_q]  <= h_new;
          if (u_q < 6'(NI)) xr_q[u_q[3:0]] <= xr_q[u_q[3:0]] + 8'(dx_u);
          if (u_q == 6'(NH - 1)) state_q <= S_DONE;
          else begin u_q <= u_q + 1'b1; state_q <= S_U_RD; end
        end

        // ---- decide: output layer
        S_FC_SCAN: begin
          if (p_valid_q) fc_acc_q <= fc_acc_q + fc_dot;
          p_valid_q <= 1'b1;
          p_w_q     <= w_q[3:0];
          if (w_q == 6'(NH / 4 - 1)) state_q <= S_FC_BIAS;
          else w_q <= w_q + 1'b1;
        end
        S_FC_BIAS: begin
          fc_acc_q  <= fc_acc_q + fc_dot;       // last weight word
          p_valid_q <= 1'b0;
          state_q   <= S_FC_STORE;
        end
        S_FC_STORE: begin
          logit_q[c_q] <= fc_acc_q + (AW'(byte_of(cm_rdata_i, c_q[1:0])) <<< 7);
          fc_acc_q <= '0;
          w_q      <= '0;
          if (c_q == 4'(NC - 1)) begin c_q <= '0; state_q <= S_ARG; end
          else begin c_q <= c_q + 1'b1; state_q <= S_FC_SCAN; end
        end
        S_ARG: begin
          // first index of the maximum, margin over the largest other logit
          if (c_q == '0) begin
            best_q <= '0; best_v_q <= logit_q[0]; second_ok_q <= 1'b0;
          end else if (logit_q[c_q] > best_v_q) begin
            best_q <= c_q; best_v_q <= logit_q[c_q]; second_v_q <= best_v_q; second_ok_q <= 1'b1;
          end else if (!second_ok_q || logit_q[c_q] > second_v_q) begin
            second_v_q <= logit_q[c_q]; second_ok_q <= 1'b1;
          end
          if (c_q == 4'(NC - 1)) state_q <= S_MARGIN;
          else c_q <= c_q + 1'b1;
        end
        S_MARGIN: begin
          margin_q <= (margin_full > 65535) ? 16'hFFFF : 16'(margin_full);
          state_q  <= S_DONE;
        end

        S_DONE: state_q <= S_IDLE;
        default: state_q <= S_IDLE;
      endcase
    end
  end


  // ---------------------------------------------------------------- outputs
  assign busy_o   = (state_q != S_IDLE);
  assign done_o   = (state_q == S_DONE);
  assign best_o   = best_q;
  assign margin_o = margin_q;
  assign nz_x_o   = nz_x_q;
  assign nz_h_o   = nz_h_q;
  always_comb begin
    for (int c = 0; c < NC; c++)
      score_o[16*c +: 16] = sat16((AW+1)'(logit_q[c]));
    for (int u = 0; u < NH; u++)
      h_o[8*u +: 8] = h_q[u];
  end

endmodule

`default_nettype wire

`endif

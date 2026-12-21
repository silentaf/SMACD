// SPDX-FileCopyrightText: 2026 Aman Gupta
// SPDX-License-Identifier: Apache-2.0
// Description: Tier 1 keyword classifier: delta-GRU engine, its SRAM macros, the GRU registers,
// an 8-frame pre-trigger ring buffer, the energy trigger and the decision-window controller.
//
// Register bus: the SPI slave in dw_frontend forwards every address it does not decode itself.
// Reads are registered: bus_rdata_o is valid from the cycle after bus_rd_i and holds until the next
// read. SRAM contents are reachable over the bus only while the GRU is off (en_i = 0): writes are
// ignored and reads return 0 while it is on.
//
// Decision window (doc/deltawake_architecture.md): while en_i is high, every frame is stored in the
// ring buffer and its energy e = sum(feat - offset) is compared with VAD_CFG. In floor mode
// (VAD_CFG[20], the default) the comparison is e - floor > level, where the noise floor falls to e at
// once when e is lower and otherwise rises by VAD_CFG[23:21] a frame. In absolute mode it is
// e > level. After VAD_CFG[19:16] consecutive frames above the level, the engine is reset and fed WINDOW[11:8] frames (at most 6, so
// the 8-slot ring never wraps onto unread frames) from before
// the trigger frame, the trigger frame and the frames after it, WINDOW[7:0] frames in total. Then it
// decides once: wake_o pulses when the best class is in WAKE_CFG[11:0] and its margin over the next
// class is at least WAKE_CFG[31:16]. A step takes about 4400 cycles, a frame 16384, so the engine
// catches up with the buffered frames during the window.
//
// SRAM C (256 x 32): output layer at words 0..194, ring buffer at words 200..231 (4 words a frame).

`ifndef __DW_GRU_TOP__
`define __DW_GRU_TOP__

`default_nettype none

module dw_gru_top (
  `ifdef USE_POWER_PINS
  inout  wire          VDD,
  inout  wire          VSS,
  `endif
  input  logic         clk_i,
  input  logic         rst_ni,
  input  logic         en_i,           // CTRL[1]

  input  logic         bus_wr_i,
  input  logic         bus_rd_i,
  input  logic [15:0]  bus_addr_i,
  input  logic [31:0]  bus_wdata_i,
  output logic [31:0]  bus_rdata_o,

  input  logic [127:0] feat_i,         // latest features, stable between feat_valid_i pulses
  input  logic         feat_valid_i,

  output logic         wake_o,         // one-cycle pulse on a passing decision
  output logic         busy_o          // a decision window is open
);

  // ---------------------------------------------------------------- reset synchronizer
  // rst_ni asserts asynchronously and is released synchronously. Every flop below uses rst_n.
  logic [1:0] rst_s;
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) rst_s <= '0;
    else         rst_s <= {rst_s[0], 1'b1};
  end
  wire rst_n = rst_s[1];

  // ---------------------------------------------------------------- registers
  logic [11:0]  wake_mask_q;
  logic [15:0]  wake_margin_q;
  logic [7:0]   tx_q, th_q;
  logic [7:0]   win_len_q;
  logic [3:0]   win_pre_q;
  logic [15:0]  vad_level_q;
  logic [3:0]   vad_need_q;
  logic         vad_floor_q;          // 1: level is relative to the tracked noise floor
  logic [2:0]   vad_rise_q;           // floor rise per frame
  logic [127:0] offset_q;

  // ---------------------------------------------------------------- engine
  logic         cmd_valid, core_busy, core_done;
  logic [1:0]   cmd;
  logic [127:0] x_vec;
  logic         wm_re, cm_re, mm_re, mm_we;
  logic [11:0]  wm_addr;
  logic [7:0]   cm_addr;
  logic [5:0]   mm_addr;
  logic [31:0]  wm_rdata, cm_rdata;
  logic [63:0]  mm_wdata, mm_bm, mm_rdata;
  logic [191:0] score;
  logic [3:0]   best;
  logic [15:0]  margin, nz_x, nz_h;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [511:0] h_vec;                 // hidden state, for the debug bus in a later version
  /* verilator lint_on UNUSEDSIGNAL */

  dw_gru_core i_core (
    .clk_i, .rst_ni (rst_n),
    .cmd_valid_i (cmd_valid), .cmd_i (cmd), .busy_o (core_busy), .done_o (core_done),
    .x_i (x_vec), .tx_i (tx_q), .th_i (th_q),
    .wm_re_o (wm_re), .wm_addr_o (wm_addr), .wm_rdata_i (wm_rdata),
    .cm_re_o (cm_re), .cm_addr_o (cm_addr), .cm_rdata_i (cm_rdata),
    .mm_re_o (mm_re), .mm_we_o (mm_we), .mm_addr_o (mm_addr), .mm_wdata_o (mm_wdata), .mm_bm_o (mm_bm),
    .mm_rdata_i (mm_rdata),
    .score_o (score), .best_o (best), .margin_o (margin), .h_o (h_vec), .nz_x_o (nz_x), .nz_h_o (nz_h)
  );

  // ---------------------------------------------------------------- bus decode
  wire in_a = (bus_addr_i[15:11] == 5'b00010);        // 0x1000..0x17FF
  wire in_b = (bus_addr_i[15:11] == 5'b00011);        // 0x1800..0x1FFF
  wire in_c = (bus_addr_i[15:8]  == 8'h20);           // 0x2000..0x20FF
  wire bus_sram = !en_i && (in_a || in_b || in_c);

  // ---------------------------------------------------------------- controller
  typedef enum logic [2:0] {C_LISTEN, C_RESET, C_RUN, C_LOAD, C_STEP, C_DECIDE} cstate_t;
  cstate_t      cs_q;
  logic [2:0]   wr_ptr_q, rd_ptr_q;          // ring slots
  logic [3:0]   filled_q;                    // frames in the ring, saturates at 8
  logic [3:0]   vad_cnt_q;
  logic [7:0]   left_q;                      // frames still to feed in this window
  logic [1:0]   ld_cnt_q;
  logic         ld_wait_q;                   // the last ring read arrives this cycle
  logic [127:0] fbuf_q;                      // frame read back from the ring

  // ring writes: 4 words of feat_i after every feat_valid_i
  logic         rw_pend_q, rw_act_q;
  logic [1:0]   rw_cnt_q;
  wire          ctl_uses_c = (cs_q == C_LOAD) || (cs_q == C_DECIDE);
  wire          rw_start   = rw_pend_q && !rw_act_q && !ctl_uses_c;

  // frame energy for the trigger: sum of (feature - offset)
  logic signed [15:0] energy;
  always_comb begin
    energy = '0;
    for (int c = 0; c < 16; c++)
      energy += 16'(signed'({1'b0, feat_i[8*c +: 8]})) - 16'(signed'({1'b0, offset_q[8*c +: 8]}));
  end
  // noise floor, updated every frame while the GRU is on (model/scripts/eval_stream.py, trigger())
  logic signed [15:0] floor_q;
  logic               floor_ok_q;     // floor_q holds a value
  logic signed [15:0] floor_new;
  always_comb begin
    if (!floor_ok_q || energy >= floor_q) floor_new = (floor_ok_q ? floor_q : energy) + 16'(vad_rise_q);
    else                                  floor_new = energy;
  end
  wire signed [16:0] above = vad_floor_q ? 17'(energy) - 17'(floor_new) : 17'(energy);
  wire vad_hit = (above > signed'(17'(vad_level_q)));

  always_ff @(posedge clk_i or negedge rst_n) begin
    if (!rst_n) begin
      floor_q    <= '0;
      floor_ok_q <= 1'b0;
    end else if (!en_i) begin
      floor_ok_q <= 1'b0;
    end else if (feat_valid_i) begin
      floor_q    <= floor_new;
      floor_ok_q <= 1'b1;
    end
  end

  // engine inputs: x = sat8(feature - offset)
  always_comb begin
    for (int c = 0; c < 16; c++) begin
      logic signed [9:0] d;
      d = 10'({2'b0, fbuf_q[8*c +: 8]}) - 10'({2'b0, offset_q[8*c +: 8]});
      x_vec[8*c +: 8] = (d > 127) ? 8'sd127 : (d < -128) ? -8'sd128 : d[7:0];
    end
  end

  /* verilator lint_off UNUSEDSIGNAL */
  logic [3:0] pre_eff;               // at most 6, bit 3 is never used
  /* verilator lint_on UNUSEDSIGNAL */
  assign pre_eff = (win_pre_q > filled_q) ? filled_q : win_pre_q;   // only frames really stored, at most 6

  always_ff @(posedge clk_i or negedge rst_n) begin
    if (!rst_n) begin
      cs_q      <= C_LISTEN;
      wr_ptr_q  <= '0;
      rd_ptr_q  <= '0;
      filled_q  <= '0;
      vad_cnt_q <= '0;
      left_q    <= '0;
      ld_cnt_q  <= '0;
      ld_wait_q <= 1'b0;
      fbuf_q    <= '0;
      rw_pend_q <= 1'b0;
      rw_act_q  <= 1'b0;
      rw_cnt_q  <= '0;
      cmd_valid <= 1'b0;
      cmd       <= '0;
      wake_o    <= 1'b0;
    end else begin
      cmd_valid <= 1'b0;
      wake_o    <= 1'b0;

      // ---- ring write engine
      if (rw_start) begin
        rw_act_q  <= 1'b1;
        rw_cnt_q  <= '0;
        rw_pend_q <= 1'b0;
      end else if (rw_act_q) begin
        rw_cnt_q <= rw_cnt_q + 1'b1;
        if (rw_cnt_q == 2'd3) begin
          rw_act_q <= 1'b0;
          wr_ptr_q <= wr_ptr_q + 1'b1;
          if (filled_q != 4'd8) filled_q <= filled_q + 1'b1;
        end
      end

      if (!en_i) begin
        cs_q      <= C_LISTEN;
        vad_cnt_q <= '0;
        filled_q  <= '0;
        rw_pend_q <= 1'b0;
        rw_act_q  <= 1'b0;
      end else begin
        // at most one write is outstanding: a write waits at most for one decision (about 250
        // cycles), frames are 16384 cycles apart, so the slot is always wr_ptr_q
        if (feat_valid_i) rw_pend_q <= 1'b1;
        unique case (cs_q)
          C_LISTEN: if (feat_valid_i) begin
            if (vad_hit) begin
              if (vad_cnt_q + 1'b1 >= vad_need_q && !core_busy) begin
                // the trigger frame goes to slot wr_ptr_q (no write is pending in this state
                // for longer than 4 cycles, far less than a frame)
                rd_ptr_q  <= wr_ptr_q - 3'(pre_eff);
                left_q    <= win_len_q;
                vad_cnt_q <= '0;
                cmd       <= 2'd0;              // CMD_RESET
                cmd_valid <= 1'b1;
                cs_q      <= C_RESET;
              end else vad_cnt_q <= vad_cnt_q + 1'b1;
            end else vad_cnt_q <= '0;
          end
          C_RESET: if (core_done) cs_q <= C_RUN;
          C_RUN: begin
            if (left_q == '0) begin
              if (!rw_pend_q && !rw_act_q && !core_busy) begin
                cmd       <= 2'd2;              // CMD_DECIDE
                cmd_valid <= 1'b1;
                cs_q      <= C_DECIDE;
              end
            end else if (rd_ptr_q != wr_ptr_q && !rw_pend_q && !rw_act_q && !core_busy) begin
              ld_cnt_q  <= '0;
              ld_wait_q <= 1'b0;
              cs_q      <= C_LOAD;
            end
          end
          C_LOAD: begin
            // ring reads issue at ld_cnt 0..3 and arrive one cycle later
            if (ld_wait_q || ld_cnt_q != 2'd0) fbuf_q <= {cm_rdata, fbuf_q[127:32]};
            if (!ld_wait_q) begin
              ld_cnt_q <= ld_cnt_q + 1'b1;
              if (ld_cnt_q == 2'd3) ld_wait_q <= 1'b1;
            end else begin
              rd_ptr_q  <= rd_ptr_q + 1'b1;
              left_q    <= left_q - 1'b1;
              cmd       <= 2'd1;                // CMD_STEP
              cmd_valid <= 1'b1;
              cs_q      <= C_STEP;
            end
          end
          C_STEP: if (core_done) cs_q <= C_RUN;
          C_DECIDE: if (core_done) begin
            // best and margin are valid with done
            wake_o <= wake_mask_q[best] && (margin >= wake_margin_q);
            cs_q   <= C_LISTEN;
          end
          default: cs_q <= C_LISTEN;
        endcase
      end
    end
  end

  assign busy_o = (cs_q != C_LISTEN);

  // ---------------------------------------------------------------- SRAM C port
  logic        c_men, c_wen, c_ren;
  logic [7:0]  c_addr;
  logic [31:0] c_din;
  always_comb begin
    c_men = 1'b0; c_wen = 1'b0; c_ren = 1'b0; c_addr = '0; c_din = '0;
    if (bus_sram && in_c && (bus_wr_i || bus_rd_i)) begin
      c_men = 1'b1; c_wen = bus_wr_i; c_ren = bus_rd_i; c_addr = bus_addr_i[7:0]; c_din = bus_wdata_i;
    end else if (cm_re) begin
      c_men = 1'b1; c_ren = 1'b1; c_addr = cm_addr;
    end else if (cs_q == C_LOAD && !ld_wait_q) begin
      c_men = 1'b1; c_ren = 1'b1; c_addr = 8'd200 + {3'd0, rd_ptr_q, ld_cnt_q};
    end else if (rw_act_q) begin
      c_men = 1'b1; c_wen = 1'b1; c_addr = 8'd200 + {3'd0, wr_ptr_q, rw_cnt_q};
      c_din = feat_i[32*rw_cnt_q +: 32];
    end
  end

  // ---------------------------------------------------------------- SRAM A and B ports
  logic        a_men, a_wen, a_ren, b_men, b_wen, b_ren;
  logic [10:0] ab_addr;
  logic [31:0] ab_din;
  logic [31:0] a_dout, b_dout;
  logic        wm_hi_q;
  always_comb begin
    a_men = 1'b0; a_wen = 1'b0; a_ren = 1'b0;
    b_men = 1'b0; b_wen = 1'b0; b_ren = 1'b0;
    ab_addr = wm_addr[10:0]; ab_din = bus_wdata_i;
    if (bus_sram && (in_a || in_b) && (bus_wr_i || bus_rd_i)) begin
      ab_addr = bus_addr_i[10:0];
      if (in_a) begin a_men = 1'b1; a_wen = bus_wr_i; a_ren = bus_rd_i; end
      else      begin b_men = 1'b1; b_wen = bus_wr_i; b_ren = bus_rd_i; end
    end else if (wm_re) begin
      if (!wm_addr[11]) begin a_men = 1'b1; a_ren = 1'b1; end
      else              begin b_men = 1'b1; b_ren = 1'b1; end
    end
  end
  always_ff @(posedge clk_i or negedge rst_n) begin
    if (!rst_n)    wm_hi_q <= 1'b0;
    else if (wm_re) wm_hi_q <= wm_addr[11];
  end
  assign wm_rdata = wm_hi_q ? b_dout : a_dout;

  RM_IHPSG13_1P_2048x32_c2_bm_bist i_sram_a (
    .A_CLK (clk_i), .A_MEN (a_men), .A_WEN (a_wen), .A_REN (a_ren), .A_ADDR (ab_addr),
    .A_DIN (ab_din), .A_DLY (1'b1), .A_DOUT (a_dout), .A_BM ('1),
    .A_BIST_CLK (1'b0), .A_BIST_EN (1'b0), .A_BIST_MEN (1'b0), .A_BIST_WEN (1'b0),
    .A_BIST_REN (1'b0), .A_BIST_ADDR ('0), .A_BIST_DIN ('0), .A_BIST_BM ('0)
  );

  RM_IHPSG13_1P_2048x32_c2_bm_bist i_sram_b (
    .A_CLK (clk_i), .A_MEN (b_men), .A_WEN (b_wen), .A_REN (b_ren), .A_ADDR (ab_addr),
    .A_DIN (ab_din), .A_DLY (1'b1), .A_DOUT (b_dout), .A_BM ('1),
    .A_BIST_CLK (1'b0), .A_BIST_EN (1'b0), .A_BIST_MEN (1'b0), .A_BIST_WEN (1'b0),
    .A_BIST_REN (1'b0), .A_BIST_ADDR ('0), .A_BIST_DIN ('0), .A_BIST_BM ('0)
  );

  RM_IHPSG13_1P_256x32_c2_bm_bist i_sram_c (
    .A_CLK (clk_i), .A_MEN (c_men), .A_WEN (c_wen), .A_REN (c_ren), .A_ADDR (c_addr),
    .A_DIN (c_din), .A_DLY (1'b1), .A_DOUT (cm_rdata), .A_BM ('1),
    .A_BIST_CLK (1'b0), .A_BIST_EN (1'b0), .A_BIST_MEN (1'b0), .A_BIST_WEN (1'b0),
    .A_BIST_REN (1'b0), .A_BIST_ADDR ('0), .A_BIST_DIN ('0), .A_BIST_BM ('0)
  );

  RM_IHPSG13_1P_64x64_c2_bm_bist i_sram_m (
    .A_CLK (clk_i), .A_MEN (mm_re | mm_we), .A_WEN (mm_we), .A_REN (mm_re), .A_ADDR (mm_addr),
    .A_DIN (mm_wdata), .A_DLY (1'b1), .A_DOUT (mm_rdata), .A_BM (mm_bm),
    .A_BIST_CLK (1'b0), .A_BIST_EN (1'b0), .A_BIST_MEN (1'b0), .A_BIST_WEN (1'b0),
    .A_BIST_REN (1'b0), .A_BIST_ADDR ('0), .A_BIST_DIN ('0), .A_BIST_BM ('0)
  );

  // ---------------------------------------------------------------- registers and reads
  wire in_offset = (bus_addr_i[15:2] == 14'h000C);    // 0x0030..0x0033
  wire in_score  = (bus_addr_i >= 16'h0050) && (bus_addr_i <= 16'h0055);
  logic [2:0]  score_w;
  assign score_w = 3'(bus_addr_i - 16'h0050);

  logic [1:0]  rsel_q;                                // 0 register, 1 A, 2 B, 3 C
  logic [31:0] reg_rdata_q;

  always_ff @(posedge clk_i or negedge rst_n) begin
    if (!rst_n) begin
      wake_mask_q   <= 12'h3FF;        // the 10 keywords, not silence and unknown
      wake_margin_q <= '0;
      tx_q          <= 8'd3;
      th_q          <= 8'd12;
      win_len_q     <= 8'd62;
      win_pre_q     <= 4'd6;
      vad_level_q   <= 16'd200;      // defaults from model/scripts/eval_stream.py
      vad_need_q    <= 4'd2;
      vad_floor_q   <= 1'b1;
      vad_rise_q    <= 3'd4;
      offset_q      <= '0;
      rsel_q        <= '0;
      reg_rdata_q   <= '0;
    end else begin
      if (bus_wr_i) begin
        unique case (bus_addr_i)
          16'h0004: begin wake_mask_q <= bus_wdata_i[11:0]; wake_margin_q <= bus_wdata_i[31:16]; end
          16'h0005: begin tx_q <= bus_wdata_i[7:0]; th_q <= bus_wdata_i[15:8]; end
          16'h0006: begin win_len_q <= bus_wdata_i[7:0]; win_pre_q <= (bus_wdata_i[11:8] > 4'd6) ? 4'd6 : bus_wdata_i[11:8]; end
          16'h0009: begin
            vad_level_q <= bus_wdata_i[15:0];
            vad_need_q  <= bus_wdata_i[19:16];
            vad_floor_q <= bus_wdata_i[20];
            vad_rise_q  <= bus_wdata_i[23:21];
          end
          default: if (in_offset) offset_q[32*bus_addr_i[1:0] +: 32] <= bus_wdata_i;
        endcase
      end
      if (bus_rd_i) begin
        rsel_q      <= bus_sram ? (in_a ? 2'd1 : in_b ? 2'd2 : 2'd3) : 2'd0;
        reg_rdata_q <= '0;
        unique case (bus_addr_i)
          16'h0004: reg_rdata_q <= {wake_margin_q, 4'd0, wake_mask_q};
          16'h0005: reg_rdata_q <= {16'd0, th_q, tx_q};
          16'h0006: reg_rdata_q <= {20'd0, win_pre_q, win_len_q};
          16'h0009: reg_rdata_q <= {8'd0, vad_rise_q, vad_floor_q, vad_need_q, vad_level_q};
          16'h0056: reg_rdata_q <= {margin, 12'd0, best};
          16'h0057: reg_rdata_q <= {nz_h, nz_x};
          default: begin
            if (in_offset) reg_rdata_q <= offset_q[32*bus_addr_i[1:0] +: 32];
            if (in_score)  reg_rdata_q <= score[32*score_w +: 32];
          end
        endcase
      end
    end
  end

  always_comb begin
    unique case (rsel_q)
      2'd1:    bus_rdata_o = a_dout;
      2'd2:    bus_rdata_o = b_dout;
      2'd3:    bus_rdata_o = cm_rdata;
      default: bus_rdata_o = reg_rdata_q;
    endcase
  end

endmodule

`default_nettype wire

`endif

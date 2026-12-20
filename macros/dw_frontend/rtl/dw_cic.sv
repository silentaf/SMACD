// SPDX-FileCopyrightText: 2026 Aman Gupta
// SPDX-License-Identifier: Apache-2.0
// Description: PDM receiver and CIC decimator (order 4, ratio 64) with PCM conversion.
// Bit-exact with model/dwmodel/pdm.py (cic_decimate, cic_to_pcm):
// integrators and combs are chained inside one clock cycle and wrap modulo
// 2**25, output k is taken after input sample 64k+63, pcm = sat16((cic - 2**23) >>> (8 - gain)).

`default_nettype none
`ifndef __DW_CIC__
`define __DW_CIC__

module dw_cic #(
  parameter int unsigned ORDER = 4,
  parameter int unsigned LOG2R = 6,
  parameter int unsigned W     = 1 + ORDER * LOG2R   // 25
)(
  input  logic               clk_i,
  input  logic               rst_ni,      // active-low, synchronous to clk_i after the reset synchronizer
  input  logic               en_i,        // front end on: integrate one PDM bit per clock
  input  logic               pdm_i,       // PDM data, already registered at the pad
  input  logic [3:0]         gain_i,      // 0..8, values above 8 act as 8
  output logic signed [15:0] pcm_o,
  output logic               pcm_valid_o  // one-cycle pulse per output sample
);

  logic [W-1:0]     integ_q [ORDER];
  logic [W-1:0]     integ_d [ORDER];
  logic [W-1:0]     comb_q  [ORDER];
  logic [W-1:0]     comb_x  [ORDER+1];
  logic [LOG2R-1:0] phase_q;

  // Integrator chain: each stage adds the updated value of the stage before it
  always_comb begin
    integ_d[0] = integ_q[0] + W'(pdm_i);
    for (int i = 1; i < ORDER; i++) begin
      integ_d[i] = integ_q[i] + integ_d[i-1];
    end
  end

  // Comb chain on the decimated sample
  always_comb begin
    comb_x[0] = integ_d[ORDER-1];
    for (int i = 0; i < ORDER; i++) begin
      comb_x[i+1] = comb_x[i] - comb_q[i];
    end
  end

  wire last_phase = (phase_q == {LOG2R{1'b1}});

  always_ff @(posedge clk_i) begin
    if (!rst_ni) begin
      phase_q <= '0;
      for (int i = 0; i < ORDER; i++) begin
        integ_q[i] <= '0;
        comb_q[i]  <= '0;
      end
    end else if (en_i) begin
      phase_q <= phase_q + 1'b1;
      for (int i = 0; i < ORDER; i++) begin
        integ_q[i] <= integ_d[i];
      end
      if (last_phase) begin
        for (int i = 0; i < ORDER; i++) begin
          comb_q[i] <= comb_x[i];
        end
      end
    end
  end

  // PCM conversion: remove the 0/1 offset (needs W+1 bits signed), shift, saturate
  logic signed [W:0]  centred;
  logic signed [W:0]  shifted;
  logic [3:0]         shift;
  assign centred = $signed({1'b0, comb_x[ORDER]}) - $signed((W+1)'(1) <<< (W-2));
  assign shift   = (gain_i > 4'd8) ? 4'd0 : 4'd8 - gain_i;
  assign shifted = centred >>> shift;

  always_ff @(posedge clk_i) begin
    if (!rst_ni) begin
      pcm_o       <= '0;
      pcm_valid_o <= 1'b0;
    end else begin
      pcm_valid_o <= en_i && last_phase;
      if (en_i && last_phase) begin
        if (shifted > 32767) begin
          pcm_o <= 16'sd32767;
        end else if (shifted < -32768) begin
          pcm_o <= -16'sd32768;
        end else begin
          pcm_o <= shifted[15:0];
        end
      end
    end
  end

endmodule // dw_cic

`endif
`default_nettype wire

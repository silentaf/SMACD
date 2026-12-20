// SPDX-FileCopyrightText: 2026 Simon Dorrer and Harald Pretl
// SPDX-License-Identifier: Apache-2.0 WITH SHL-2.1
// Description: This file implements an N-bit up dw_frontend with
// synchronous reset & enable in SystemVerilog.

`default_nettype none
`ifndef __DW_FRONTEND__
`define __DW_FRONTEND__

module dw_frontend #(
  parameter int unsigned       CTR_BW  = 8,
  parameter logic [CTR_BW-1:0] CTR_MAX = 2**CTR_BW - 1
)(
  input logic               clock_i,
  input logic               reset_i,
  input logic               enable_i,

  output logic [CTR_BW-1:0] dw_frontend_value_o
);

  // Dw_frontend implementation
  always_ff @(posedge clock_i) begin
    if (reset_i) begin
      // Synchronous reset clears the dw_frontend value
      dw_frontend_value_o <= '0;
    end else if (enable_i) begin
      // Increment the dw_frontend value by 1, wrap around at CTR_MAX
      if (dw_frontend_value_o == CTR_MAX) begin
        dw_frontend_value_o <= '0;
      end else begin
        dw_frontend_value_o <= dw_frontend_value_o + 1;
      end
    end
  end

endmodule // dw_frontend

`endif
`default_nettype wire

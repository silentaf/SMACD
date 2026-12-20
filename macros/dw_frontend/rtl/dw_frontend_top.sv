// SPDX-FileCopyrightText: 2026 Simon Dorrer and Harald Pretl
// SPDX-License-Identifier: Apache-2.0 WITH SHL-2.1
// Description: This file implements the top-level wrapper module
// of the dw_frontend macro in SystemVerilog.

`default_nettype none
`ifndef __DW_FRONTEND_TOP__
`define __DW_FRONTEND_TOP__

module dw_frontend_top #(
  parameter  int unsigned CTR_MAX = `DW_FRONTEND_MAX_DEFAULT,
  localparam int unsigned CTR_BW  = $clog2(CTR_MAX + 1)
)(
  input logic               clock_i,
  input logic               reset_n_i,
  input logic               enable_i,

  output logic [CTR_BW-1:0] dw_frontend_value_o
);

  // Internal active-high reset (wrapper handles polarity conversion)
  logic reset;
  assign reset = ~reset_n_i;

  // Embed Dw_frontend
  dw_frontend #(
    .CTR_BW(CTR_BW),
    .CTR_MAX(CTR_MAX)
  ) dw_frontend_0 (
    .clock_i(clock_i),
    .reset_i(reset),
    .enable_i(enable_i),
    .dw_frontend_value_o(dw_frontend_value_o)
  );
endmodule // dw_frontend_top

`endif
`default_nettype wire

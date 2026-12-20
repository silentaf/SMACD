// SPDX-FileCopyrightText: 2026 Aman Gupta
// SPDX-License-Identifier: Apache-2.0
// Description: DeltaWake chip core. Connects the pad-ring signals to the hardened macros.
//
// Tier 0: the front end (PDM -> CIC -> 16-band filterbank -> log energy) and the SPI slave live
// in the dw_frontend_top macro. The wake output is held low until the Tier 1 delta-GRU macro is
// added.
//
// Pad mapping (see doc/pinout.md):
//   input_in[0]   pdm_data     input_in[1] test_mode   input_in[2] spi_sck
//   input_in[3]   spi_cs_n     input_in[4] spi_mosi
//   output_out[0] mic_clk      output_out[1] spi_miso  output_out[2] wake
//   output_out[3] irq          output_out[4] frame     output_out[12:5] dbg[7:0]

`default_nettype none

module deltawake_core #(
    parameter int unsigned NUM_INPUT_PADS  = 5,
    parameter int unsigned NUM_OUTPUT_PADS = 13
)(
    `ifdef USE_POWER_PINS
    inout  wire VDD,
    inout  wire VSS,
    `endif

    input  logic clk,       // 1.024 MHz system and microphone clock
    input  logic rst_n,     // reset (active low, asynchronous assert)

    input  logic [NUM_INPUT_PADS-1 :0] input_in,
    output logic [NUM_OUTPUT_PADS-1:0] output_out
);

    // ======================================================
    // Input assignments
    // ======================================================
    logic pdm_data, test_mode, spi_sck, spi_cs_n, spi_mosi;
    assign pdm_data  = input_in[0];
    assign test_mode = input_in[1];
    assign spi_sck   = input_in[2];
    assign spi_cs_n  = input_in[3];
    assign spi_mosi  = input_in[4];

    // ======================================================
    // Front end and SPI slave (hardened macro)
    // ======================================================
    logic       spi_miso, fe_irq, frame, mic_clk_en;
    logic [7:0] dbg;

    dw_frontend_top i_frontend (
        `ifdef USE_POWER_PINS
        .VDD          (VDD),
        .VSS          (VSS),
        `endif
        .clk_i        (clk),
        .rst_ni       (rst_n),
        .pdm_i        (pdm_data),
        .test_mode_i  (test_mode),
        .spi_sck_i    (spi_sck),
        .spi_cs_ni    (spi_cs_n),
        .spi_mosi_i   (spi_mosi),
        .spi_miso_o   (spi_miso),
        .irq_o        (fe_irq),
        .frame_o      (frame),
        .mic_clk_en_o (mic_clk_en),
        .dbg_o        (dbg)
    );

    // ======================================================
    // Microphone clock: glitch-free gated copy of clk
    // ======================================================
    logic mic_clk;

    dw_clkgate i_mic_clk_gate (
        .clk_i  (clk),
        .en_i   (mic_clk_en),
        .gclk_o (mic_clk)
    );

    // ======================================================
    // Output assignments
    // ======================================================
    assign output_out[0]    = mic_clk;
    assign output_out[1]    = spi_miso;
    assign output_out[2]    = 1'b0;      // wake: driven by the Tier 1 delta-GRU
    assign output_out[3]    = fe_irq;
    assign output_out[4]    = frame;
    assign output_out[12:5] = dbg;

endmodule

// Latch-based clock gate. Synthesis maps it to the PDK's integrated clock-gating cell, so the
// enable can change at any time without a glitch on the gated clock.
module dw_clkgate (
    input  logic clk_i,
    input  logic en_i,
    output logic gclk_o
);
`ifdef SYNTHESIS
    sg13g2_lgcp_1 i_icg (
        .CLK  (clk_i),
        .GATE (en_i),
        .GCLK (gclk_o)
    );
`else
    logic en_latched;
    always_latch begin
        if (!clk_i) en_latched = en_i;
    end
    assign gclk_o = clk_i & en_latched;
`endif
endmodule

`default_nettype wire

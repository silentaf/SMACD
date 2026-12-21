// SPDX-FileCopyrightText: 2026 Aman Gupta
// SPDX-License-Identifier: Apache-2.0
// Description: DeltaWake chip core. Connects the pad-ring signals to the hardened macros.
//
// dw_frontend_top (hard macro): PDM -> CIC -> 16-band filterbank -> log features, SPI slave and
// registers. dw_gru_top (hard macro with four SRAMs): energy trigger, decision window and delta-GRU
// keyword classifier, reached over the front end's register bus. The wake pin is the wake-pending
// flag, set by a passing decision and cleared through the IRQ register.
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
    logic         spi_miso, fe_irq, frame, mic_clk_en;
    logic [7:0]   dbg;
    logic [127:0] feat;
    logic         feat_valid, gru_en, gru_wake, wake_pend, gru_busy;
    logic         ext_wr, ext_rd;
    logic [15:0]  ext_addr;
    logic [31:0]  ext_wdata, ext_rdata;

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
        .dbg_o        (dbg),
        .feat_o       (feat),
        .feat_valid_o (feat_valid),
        .gru_en_o     (gru_en),
        .wake_i       (gru_wake),
        .wake_pend_o  (wake_pend),
        .gru_busy_i   (gru_busy),
        .ext_wr_o     (ext_wr),
        .ext_rd_o     (ext_rd),
        .ext_addr_o   (ext_addr),
        .ext_wdata_o  (ext_wdata),
        .ext_rdata_i  (ext_rdata)
    );

    // ======================================================
    // Keyword classifier (hardened macro with SRAMs)
    // ======================================================
    dw_gru_top i_gru (
        `ifdef USE_POWER_PINS
        .VDD          (VDD),
        .VSS          (VSS),
        `endif
        .clk_i        (clk),
        .rst_ni       (rst_n),
        .en_i         (gru_en),
        .bus_wr_i     (ext_wr),
        .bus_rd_i     (ext_rd),
        .bus_addr_i   (ext_addr),
        .bus_wdata_i  (ext_wdata),
        .bus_rdata_o  (ext_rdata),
        .feat_i       (feat),
        .feat_valid_i (feat_valid),
        .wake_o       (gru_wake),
        .busy_o       (gru_busy)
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
    assign output_out[2]    = wake_pend;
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

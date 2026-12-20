// SPDX-FileCopyrightText: 2026 Simon Dorrer and Harald Pretl
// SPDX-FileCopyrightText: 2026 Aman Gupta
// SPDX-License-Identifier: Apache-2.0 WITH SHL-2.1
// Description: DeltaWake top-level chip wrapper, derived from the JKU IHP SG13G2 chip template.
// Instantiates the padframe and the chip core: 32 pads, 8 per side.
// The padframe with bondpads, I/O cells, power ring, corners and fillers is handled by LibreLane.
// The specifications can be found in doc/specifications.md.
// The pinout mapping can be found in doc/pinout.md.
// The floorplan can be found in doc/floorplan.md.

`default_nettype none

module deltawake_top #(
    // Power / ground pads for the 1.2 V digital core
    parameter int unsigned NUM_VDD_PADS    = 3,
    parameter int unsigned NUM_VSS_PADS    = 3,

    // Power / ground pads for I/O
    parameter int unsigned NUM_IOVDD_PADS  = 3,
    parameter int unsigned NUM_IOVSS_PADS  = 3,

    // Signal pads
    parameter int unsigned NUM_INPUT_PADS  = 5,  // excluding clock and reset pads
    parameter int unsigned NUM_OUTPUT_PADS = 13
) (
    `ifdef USE_POWER_PINS
    inout wire IOVDD,
    inout wire IOVSS,
    inout wire VDD,
    inout wire VSS,
    `endif
    inout wire                       clk_PAD,
    inout wire                       rst_n_PAD,
    inout wire [NUM_INPUT_PADS-1 :0] input_PAD,
    inout wire [NUM_OUTPUT_PADS-1:0] output_PAD
);

    // ======================================================
    // Internal nets
    // ======================================================
    // Clock
    logic                       clk_PAD2CORE;

    // Reset
    logic                       rst_n_PAD2CORE;

    // Inputs
    logic [NUM_INPUT_PADS-1 :0] input_PAD2CORE;

    // Outputs
    logic [NUM_OUTPUT_PADS-1:0] output_CORE2PAD;

    // ======================================================

    // ======================================================
    // VDD - PAD INSTANCES
    // ======================================================
    generate
        for (genvar i = 0; i < NUM_VDD_PADS; i++) begin : g_vdd_pads
            (* keep *)
            sg13g2_IOPadVdd vdd_pad (
                `ifdef USE_POWER_PINS
                .iovdd (IOVDD),
                .iovss (IOVSS),
                .vdd   (VDD),
                .vss   (VSS)
                `endif
            );
        end
    endgenerate
    // ======================================================

    // ======================================================
    // VSS - PAD INSTANCES
    // ======================================================
    generate
        for (genvar i = 0; i < NUM_VSS_PADS; i++) begin : g_vss_pads
            (* keep *)
            sg13g2_IOPadVss vss_pad (
                `ifdef USE_POWER_PINS
                .iovdd (IOVDD),
                .iovss (IOVSS),
                .vdd   (VDD),
                .vss   (VSS)
                `endif
            );
        end
    endgenerate
    // ======================================================

    // ======================================================
    // IOVDD - PAD INSTANCES
    // ======================================================
    generate
        for (genvar i = 0; i < NUM_IOVDD_PADS; i++) begin : g_iovdd_pads
            (* keep *)
            sg13g2_IOPadIOVdd iovdd_pad (
                `ifdef USE_POWER_PINS
                .iovdd (IOVDD),
                .iovss (IOVSS),
                .vdd   (VDD),
                .vss   (VSS)
                `endif
            );
        end
    endgenerate
    // ======================================================

    // ======================================================
    // IOVSS - PAD INSTANCES
    // ======================================================
    generate
        for (genvar i = 0; i < NUM_IOVSS_PADS; i++) begin : g_iovss_pads
            (* keep *)
            sg13g2_IOPadIOVss iovss_pad (
                `ifdef USE_POWER_PINS
                .iovdd (IOVDD),
                .iovss (IOVSS),
                .vdd   (VDD),
                .vss   (VSS)
                `endif
            );
        end
    endgenerate
    // ======================================================

    // ======================================================
    // CLOCK - PAD INSTANCE
    // ======================================================
    sg13g2_IOPadIn clk_pad (
        `ifdef USE_POWER_PINS
        .iovdd (IOVDD),
        .iovss (IOVSS),
        .vdd   (VDD),
        .vss   (VSS),
        `endif
        .p2c   (clk_PAD2CORE),
        .pad   (clk_PAD)
    );
    // ======================================================

    // ======================================================
    // RESET - PAD INSTANCE (active low)
    // ======================================================
    sg13g2_IOPadIn rst_n_pad (
        `ifdef USE_POWER_PINS
        .iovdd (IOVDD),
        .iovss (IOVSS),
        .vdd   (VDD),
        .vss   (VSS),
        `endif
        .p2c   (rst_n_PAD2CORE),
        .pad   (rst_n_PAD)
    );
    // ======================================================

    // ======================================================
    // SIGNAL INPUTS - PAD INSTANCES
    // ======================================================
    generate
        for (genvar i = 0; i < NUM_INPUT_PADS; i++) begin : g_inputs
            sg13g2_IOPadIn input_pad (
                `ifdef USE_POWER_PINS
                .iovdd (IOVDD),
                .iovss (IOVSS),
                .vdd   (VDD),
                .vss   (VSS),
                `endif
                .p2c   (input_PAD2CORE[i]),
                .pad   (input_PAD[i])
            );
        end
    endgenerate
    // ======================================================

    // ======================================================
    // SIGNAL OUTPUTS - PAD INSTANCES
    // ======================================================
    generate
        for (genvar i = 0; i < NUM_OUTPUT_PADS; i++) begin : g_outputs
            // 4 mA is plenty at 1 MHz and keeps supply bounce and I/O power low
            sg13g2_IOPadOut4mA output_pad (
                `ifdef USE_POWER_PINS
                .iovdd (IOVDD),
                .iovss (IOVSS),
                .vdd   (VDD),
                .vss   (VSS),
                `endif
                .c2p   (output_CORE2PAD[i]),
                .pad   (output_PAD[i])
            );
        end
    endgenerate
    // ======================================================

    // ======================================================
    // CORE DESIGN
    // ======================================================
    deltawake_core #(
        .NUM_INPUT_PADS  (NUM_INPUT_PADS),
        .NUM_OUTPUT_PADS (NUM_OUTPUT_PADS)
    ) i_deltawake_core (
        `ifdef USE_POWER_PINS
        .VDD            (VDD),
        .VSS            (VSS),
        `endif

        .clk            (clk_PAD2CORE),
        .rst_n          (rst_n_PAD2CORE),

        .input_in       (input_PAD2CORE),

        .output_out     (output_CORE2PAD)
    );
    // ======================================================


endmodule

`default_nettype wire

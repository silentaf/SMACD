// SPDX-FileCopyrightText: 2026 Aman Gupta
// SPDX-License-Identifier: Apache-2.0
// Description: Global constants of the dw_frontend macro, shared with the testbenches.
// Defines instead of a package: Yosys cannot parse `import pkg::*` in a module header.

`ifndef __DW_CONSTANTS__
`define __DW_CONSTANTS__

// System and PDM clock in Hz
`define CLK_FREQ_DEFAULT 1024000

`endif

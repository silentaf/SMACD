// SPDX-FileCopyrightText: 2026 Aman Gupta
// SPDX-License-Identifier: Apache-2.0
// Description: SPI slave (mode 0) oversampled by the system clock, one clock domain.
// spi_sck must be at most clk/8: MISO changes about 3 clk cycles after the falling SCK edge. Transaction: command byte, 16-bit word address (MSB
// first), then 32-bit data words (MSB first) with the address incrementing per word.
//   0x02 write: data words on MOSI, each one becomes a one-cycle wr_o strobe
//   0x03 read:  8 dummy clocks, then data words on MISO
// Read data is requested one word ahead (rd_o) and must be valid on rdata_i one cycle later.

`default_nettype none
`ifndef __DW_SPI__
`define __DW_SPI__

module dw_spi (
  input  logic        clk_i,
  input  logic        rst_ni,
  input  logic        sck_i,
  input  logic        cs_ni,
  input  logic        mosi_i,
  output logic        miso_o,
  output logic        wr_o,
  output logic        rd_o,
  output logic [15:0] addr_o,
  output logic [31:0] wdata_o,
  input  logic [31:0] rdata_i
);

  localparam logic [7:0] CMD_WRITE = 8'h02;
  localparam logic [7:0] CMD_READ  = 8'h03;

  // Synchronizers and edge detection
  logic [2:0] sck_s;
  logic [1:0] cs_s;
  logic [1:0] mosi_s;
  always_ff @(posedge clk_i) begin
    if (!rst_ni) begin
      sck_s  <= '0;
      cs_s   <= '1;
      mosi_s <= '0;
    end else begin
      sck_s  <= {sck_s[1:0], sck_i};
      cs_s   <= {cs_s[0], cs_ni};
      mosi_s <= {mosi_s[0], mosi_i};
    end
  end
  wire active = !cs_s[1];
  wire sck_re = active && (sck_s[2:1] == 2'b01);
  wire sck_fe = active && (sck_s[2:1] == 2'b10);

  logic [15:0] cnt_q;       // rising edges seen in this transaction, wraps 120 -> 88 in the data phase
  logic [7:0]  cmd_q;
  logic [30:0] sh_in_q;
  logic [31:0] sh_out_q;
  logic [31:0] rbuf_q;
  logic        rd_pend_q;

  wire [15:0] cnt_n = cnt_q + 16'd1;

  always_ff @(posedge clk_i) begin
    if (!rst_ni) begin
      cnt_q     <= '0;
      cmd_q     <= '0;
      sh_in_q   <= '0;
      sh_out_q  <= '0;
      rbuf_q    <= '0;
      addr_o    <= '0;
      wdata_o   <= '0;
      wr_o      <= 1'b0;
      rd_o      <= 1'b0;
      rd_pend_q <= 1'b0;
    end else begin
      wr_o      <= 1'b0;
      rd_o      <= 1'b0;
      rd_pend_q <= rd_o;
      if (rd_pend_q) begin
        rbuf_q <= rdata_i;
      end
      if (!active) begin
        cnt_q    <= '0;
        sh_out_q <= '0;
      end else begin
        if (sck_re) begin
          sh_in_q <= {sh_in_q[29:0], mosi_s[1]};
          // 120 and 88 are both 24 mod 32 and past the header, so word boundaries stay where they
          // are and bursts of any length work (a saturating counter lost the word after bit 65535)
          cnt_q <= (cnt_n == 16'd120) ? 16'd88 : cnt_n;
          if (cnt_n == 16'd8) begin
            cmd_q <= {sh_in_q[6:0], mosi_s[1]};
          end
          if (cnt_n == 16'd24) begin
            addr_o <= {sh_in_q[14:0], mosi_s[1]};
            if (cmd_q == CMD_READ) rd_o <= 1'b1;
          end
          if (cmd_q == CMD_WRITE && cnt_n >= 16'd56 && cnt_n[4:0] == 5'd24) begin
            wdata_o <= {sh_in_q[30:0], mosi_s[1]};
            wr_o    <= 1'b1;
          end
        end
        // the address advances on the cycle after a write strobe or a word load
        if (wr_o) begin
          addr_o <= addr_o + 16'd1;
        end
        if (sck_fe && cmd_q == CMD_READ && cnt_q >= 16'd32) begin
          if (cnt_q[4:0] == 5'd0) begin
            sh_out_q <= rbuf_q;
            addr_o   <= addr_o + 16'd1;
            rd_o     <= 1'b1;       // prefetch the next word (address updates in the same edge)
          end else begin
            sh_out_q <= {sh_out_q[30:0], 1'b0};
          end
        end
      end
    end
  end

  assign miso_o = sh_out_q[31];

endmodule // dw_spi

`endif
`default_nettype wire

# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0

# Constraints for the place-and-route steps only. Sign-off STA reads deltawake_top.sdc.

source [file join [file dirname [file normalize [info script]]] deltawake_top.sdc]

# Extra hold margin at the SRAM macros. The SRAM inputs need about 0.35 ns hold at the fast corner,
# and the estimate before detailed routing misjudges these long nets: with 0.25 ns repair margin
# after global routing, 16 SRAM input paths still ended 0.04 ns short after detailed routing. This
# uncertainty applies only to checks clocked at the SRAM clock pins, so the hold repair adds delay
# there without padding the rest of the design. Sign-off uses the 0.1 ns of the base file.
set_clock_uncertainty -hold 0.4 [get_pins -hierarchical {*i_sram_*/A_CLK}]

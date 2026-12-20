# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Entry point of make sim-rtl-cocotb for dw_gru_core. Runs the bit-exact unit test in unit/.
# GRU_CLIPS=<n> sets the number of trained test-set clips (default 6, 24 are in the vectors file).

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "unit" / "test_dw_gru_core.py"), run_name="__main__")

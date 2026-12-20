# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: Fixed-point parameters of the DeltaWake front end (Tier 0).
# Every number the RTL must match lives here, so that the golden model, the
# test-vector generator and the documentation read one source of truth.

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class FrontEndSpec:
    # PDM input and decimation
    f_pdm: int = 1_024_000      # PDM clock in Hz, also the system clock
    cic_order: int = 4          # CIC stages (integrators = combs)
    cic_decim: int = 64         # decimation ratio, 1.024 MHz / 64 = 16 kHz
    pcm_bits: int = 16          # PCM sample width after the CIC
    pcm_gain_max: int = 8       # programmable gain 0..8 = shift of 8..0 bits

    # IIR band-pass filterbank (direct form I, shared numerator x[n] - x[n-2])
    n_channels: int = 16
    f_min_hz: float = 100.0     # lowest centre frequency (mel spaced)
    f_max_hz: float = 6000.0    # highest centre frequency
    q_min: float = 1.0          # Q is clamped to this range
    q_max: float = 8.0
    coef_bits: int = 16         # signed coefficient width
    coef_frac_bits: int = 14    # Q2.14
    guard_bits: int = 6         # extra fractional bits of the filter input and state
    state_bits: int = 24        # signed filter output and state width

    # Frame energy and log compression
    frame_len: int = 256        # samples per frame, 16 ms at 16 kHz
    energy_bits: int = 32       # unsigned accumulator of |y| over one frame
    log_frac_bits: int = 3      # log2 feature in Q5.3, 8 bits

    @property
    def fs(self) -> int:
        """PCM sample rate in Hz."""
        return self.f_pdm // self.cic_decim

    @property
    def cic_width(self) -> int:
        """CIC register width for a 0/1 input: 1 + N*log2(R)."""
        return 1 + self.cic_order * int(math.log2(self.cic_decim))

    @property
    def cic_full_scale(self) -> int:
        """CIC output for an all-ones input: R**N."""
        return self.cic_decim ** self.cic_order

    @property
    def frames_per_second(self) -> float:
        return self.fs / self.frame_len

    @property
    def feature_bits(self) -> int:
        return 5 + self.log_frac_bits

    def validate(self) -> None:
        assert self.cic_decim & (self.cic_decim - 1) == 0, "CIC decimation must be a power of two"
        assert self.f_pdm % self.cic_decim == 0
        assert self.cic_width + 1 <= 62, "CIC model uses int64"
        # Filter input (pcm difference plus guard bits) must fit the state width.
        assert self.pcm_bits + 1 + self.guard_bits <= self.state_bits
        # Worst-case products stay inside int64.
        assert self.coef_bits + self.state_bits + 2 <= 62
        # |y| summed over one frame fits the energy accumulator.
        assert (self.state_bits - 1) + int(math.log2(self.frame_len)) <= self.energy_bits
        assert self.f_max_hz < self.fs / 2


DEFAULT_SPEC = FrontEndSpec()
DEFAULT_SPEC.validate()

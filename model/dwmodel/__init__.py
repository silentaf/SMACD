# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Description: DeltaWake golden model (bit-exact reference for the RTL).

from .spec import DEFAULT_SPEC, FrontEndSpec
from .pdm import cic_decimate, cic_to_pcm, pcm_to_pdm, pdm_to_pcm, sdm2
from .filterbank import FilterbankCoefs, design_filterbank, iir_bank
from .features import features_from_pcm, features_from_pdm, frame_energy, log2_q53

__all__ = [
    "DEFAULT_SPEC", "FrontEndSpec",
    "cic_decimate", "cic_to_pcm", "pcm_to_pdm", "pdm_to_pcm", "sdm2",
    "FilterbankCoefs", "design_filterbank", "iir_bank",
    "features_from_pcm", "features_from_pdm", "frame_energy", "log2_q53",
]

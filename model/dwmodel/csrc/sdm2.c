// SPDX-FileCopyrightText: 2026 Aman Gupta
// SPDX-License-Identifier: Apache-2.0
//
// Description: Second-order single-bit sigma-delta modulator used to turn
// test audio into PDM bit streams (it stands in for the MEMS microphone).
// It is not part of the chip, so it only has to be deterministic.
// Loop: y[n] = sign(v2), v1 += x - y, v2 += v1 - y, so STF = z^-1 and
// NTF = (1 - z^-1)^2. Stable for |x| below about 0.7.

#include <stddef.h>
#include <stdint.h>

void sdm2(const double *x, uint8_t *bits, size_t n, double *state)
{
    double v1 = state[0];
    double v2 = state[1];
    for (size_t k = 0; k < n; k++) {
        const double y = (v2 >= 0.0) ? 1.0 : -1.0;
        bits[k] = (uint8_t)(y > 0.0);
        v1 += x[k] - y;
        v2 += v1 - y;
    }
    state[0] = v1;
    state[1] = v2;
}

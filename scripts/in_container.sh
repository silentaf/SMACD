#!/bin/bash
# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Runs one command inside the pinned IIC-OSIC-TOOLS container with the ihp-sg13g2 PDK selected,
# with the repository mounted at /foss/designs/dw and the current folder as the working folder.
# Usage, from anywhere inside the repository:
#   scripts/in_container.sh make sim-rtl-cocotb
#   cd macros/dw_frontend && ../../scripts/in_container.sh make librelane
# Override the image with IMAGE=<image:tag>.

set -eo pipefail

IMAGE="${IMAGE:-hpretl/iic-osic-tools:2026.12}"
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
REL="$(realpath --relative-to="$REPO" "$PWD")"

if [ "$#" -eq 0 ]; then
    echo "Usage: $0 <command> [args...]"
    exit 1
fi

exec docker run --rm -v "$REPO":/foss/designs/dw -w "/foss/designs/dw/$REL" \
    --user "$(id -u):$(id -g)" --entrypoint bash "$IMAGE" \
    -lc 'source /dockerstartup/scripts/env.sh >/dev/null 2>&1; export PDK=ihp-sg13g2; exec "$@"' bash "$@"

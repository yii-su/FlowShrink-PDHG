#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/sndlib_tv_fastcheck_common.sh"
run_sndlib_fastcheck geant_18h pdhg_cold_start "$@"

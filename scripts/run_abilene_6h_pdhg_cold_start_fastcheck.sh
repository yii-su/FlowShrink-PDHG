#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/abilene_6h_fastcheck_common.sh"
run_abilene_6h_fastcheck pdhg_cold_start "PDHG FASTCHECK" pdpd \
  TV-PDHG/cold_start_main.py --device "${DEVICE:-cuda:0}" --verbose

#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/abilene_6h_fastcheck_common.sh"
run_abilene_6h_fastcheck pdhg_warm_start "PDHG FASTCHECK" pdpd \
  TV-PDHG/rapdhg_warm_start_tv.py --device "${DEVICE:-cuda:0}" --verbose

#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/abilene_6h_fastcheck_common.sh"
run_abilene_6h_fastcheck mosek "MOSEK" pdpd \
  TV-PDHG/mosek_main.py --solver mosek --device cpu --verbose

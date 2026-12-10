#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/abilene_6h_fastcheck_common.sh"

# Restrict JAX's GPU backend to one visible CUDA device.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
run_abilene_6h_fastcheck mpax "MPAX FASTCHECK" mpax_env \
  TV-MPAX/main.py --device gpu --eps-abs "${EPS_ABS:-1e-2}" --eps-rel "${EPS_REL:-1e-7}" --verbose

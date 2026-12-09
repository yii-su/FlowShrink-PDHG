#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
START="${START:-20040301-0000}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/experiments/abilene_6h}"
INSTANCE_DIR="${OUT_DIR}/instances/${START}"
LOG_DIR="${OUT_DIR}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-mpax_env}"
PYTHON_BIN="${PYTHON_BIN:-python}"
EPS_ABS="${EPS_ABS:-1e-2}"
EPS_REL="${EPS_REL:-1e-7}"

# MPAX's JAX device 0 maps to the first CUDA device visible to this process.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

FACTORS=(
  static:Static-Ref
  cost_p0.1_a0.1:Cost-P10-A10
  cost_p0.1_a0.3:Cost-P10-A30
  cost_p0.5_a0.1:Cost-P50-A10
  cost_p0.5_a0.3:Cost-P50-A30
  capacity_p0.1_a0.1:Cap-P10-A10
  capacity_p0.1_a0.3:Cap-P10-A30
  capacity_p0.5_a0.1:Cap-P50-A10
  capacity_p0.5_a0.3:Cap-P50-A30
  joint_p0.1_a0.1:Joint-P10-A10
  joint_p0.1_a0.3:Joint-P10-A30
  joint_p0.5_a0.1:Joint-P50-A10
  joint_p0.5_a0.3:Joint-P50-A30
  deadline_tight:deadline_tight
  deadline_wide:deadline_wide
)
SEEDS=(1 2 3)

elapsed_seconds() {
  awk -v start="$1" -v end="$2" 'BEGIN { printf "%.6f", (end - start) / 1000000000 }'
}

activate_conda_env() {
  if [[ "${SKIP_CONDA_ACTIVATE:-0}" == "1" ]]; then
    return 0
  fi
  if ! command -v conda >/dev/null 2>&1; then
    echo "conda not found; activate ${CONDA_ENV_NAME} or set SKIP_CONDA_ACTIVATE=1" >&2
    return 1
  fi
  local conda_base
  conda_base="$(conda info --base)"
  # shellcheck source=/dev/null
  source "${conda_base}/etc/profile.d/conda.sh"
  if [[ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV_NAME}" ]]; then
    conda activate "${CONDA_ENV_NAME}"
  fi
}

mkdir -p "${INSTANCE_DIR}" "${LOG_DIR}"
cd "${ROOT_DIR}"
activate_conda_env

for spec in "${FACTORS[@]}"; do
  IFS=: read -r factor scenario <<< "${spec}"
  for seed in "${SEEDS[@]}"; do
    problem="${INSTANCE_DIR}/${factor}-seed=${seed}.npz"
    log_file="${LOG_DIR}/${scenario}-seed=${seed}-mpax-fastcheck.txt"

    # Generate the shared problem once; MPAX consumes the same NPZ contract as
    # the MOSEK and PDHG runs for this start, factor, and seed.
    if [[ ! -f "${problem}" ]]; then
      "${PYTHON_BIN}" TV-PDHG/abilene_problem.py \
        --start "${START}" --factor "${factor}" --seed "${seed}" \
        --output "${problem}" > /dev/null
    fi
    problem_hash="$(sha256sum "${problem}" | cut -d ' ' -f 1)"

    {
      echo "======================================================================"
      echo "BEGIN MPAX FASTCHECK ROUND 1/1 | scenario=${scenario} | seed=${seed} | $(date -Iseconds)"
      echo "CONFIG start=${START} factor=${factor} solver=mpax environment=${CONDA_DEFAULT_ENV:-unknown}"
      echo "CONFIG problem=${problem} sha256=${problem_hash}"
      echo "CONFIG device=cuda:0 JAX_backend=gpu JAX_device=gpu:0 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} jit=true verbose=true eps_abs=${EPS_ABS} eps_rel=${EPS_REL} check_tol=1e-2"
      echo "CONFIG solver defaults: iteration_limit=2147483647; no separate warm-up; one solve per scenario and seed"
      echo "COMMAND: ${PYTHON_BIN} TV-MPAX/main.py --problem ${problem} --device gpu --eps-abs ${EPS_ABS} --eps-rel ${EPS_REL} --verbose"
      echo "----------------------------------------------------------------------"
      start_time="$(date +%s%N)"
      if "${PYTHON_BIN}" TV-MPAX/main.py \
          --problem "${problem}" --device gpu \
          --eps-abs "${EPS_ABS}" --eps-rel "${EPS_REL}" --verbose; then
        status=0
      else
        status=$?
      fi
      echo "RUN_TOTAL_TIME_SEC: $(elapsed_seconds "${start_time}" "$(date +%s%N)")"
      echo "RUN_EXIT_STATUS: ${status}"
      echo "END MPAX FASTCHECK ROUND 1/1 | scenario=${scenario} | seed=${seed} | status=${status} | $(date -Iseconds)"
      echo "======================================================================"
    } > "${log_file}" 2>&1

    if (( status != 0 )); then
      echo "MPAX fastcheck failed: ${scenario}, seed=${seed}; see ${log_file}" >&2
      exit "${status}"
    fi
    echo "MPAX fastcheck complete: ${scenario}, seed=${seed} -> ${log_file}"
  done
done

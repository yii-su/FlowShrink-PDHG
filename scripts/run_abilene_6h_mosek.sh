#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
START="${START:-20040301-0000}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/experiments/abilene_6h}"
INSTANCE_DIR="${OUT_DIR}/instances/${START}"
LOG_DIR="${OUT_DIR}"
if [[ "${START}" != "20040301-0000" ]]; then
  LOG_DIR="${OUT_DIR}/${START}"
fi

# The display names follow the experiment plan; the keys are Abilene problem factors.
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

mkdir -p "${INSTANCE_DIR}" "${LOG_DIR}"
cd "${ROOT_DIR}"

for spec in "${FACTORS[@]}"; do
  IFS=: read -r factor scenario <<< "${spec}"
  for seed in "${SEEDS[@]}"; do
    problem="${INSTANCE_DIR}/${factor}-seed=${seed}.npz"
    log_file="${LOG_DIR}/${scenario}-seed=${seed}-mosek.txt"

    # Both solver scripts use this exact path and leave existing instances intact.
    if [[ ! -f "${problem}" ]]; then
      "${PYTHON_BIN}" TV-PDHG/cold_start_main.py \
        --start "${START}" --factor "${factor}" --seed "${seed}" \
        --output "${problem}" --build-only > /dev/null
    fi
    problem_hash="$(sha256sum "${problem}" | cut -d ' ' -f 1)"

    {
      echo "======================================================================"
      echo "BEGIN MOSEK ROUND 1/1 | scenario=${scenario} | seed=${seed} | $(date -Iseconds)"
      echo "CONFIG start=${START} factor=${factor} solver=mosek device=cpu"
      echo "CONFIG problem=${problem} sha256=${problem_hash}"
      echo "CONFIG defaults: check_tol=1e-5 (other solver options use CLI defaults)"
      echo "COMMAND: ${PYTHON_BIN} TV-PDHG/mosek_main.py --problem ${problem} --solver mosek --device cpu"
      echo "----------------------------------------------------------------------"
      start_time="$(date +%s%N)"
      if "${PYTHON_BIN}" TV-PDHG/mosek_main.py \
          --problem "${problem}" --solver mosek --device cpu; then
        status=0
      else
        status=$?
      fi
      echo "RUN_TOTAL_TIME_SEC: $(elapsed_seconds "${start_time}" "$(date +%s%N)")"
      echo "RUN_EXIT_STATUS: ${status}"
      echo "END MOSEK ROUND 1/1 | scenario=${scenario} | seed=${seed} | status=${status} | $(date -Iseconds)"
      echo "======================================================================"
    } > "${log_file}" 2>&1

    if (( status != 0 )); then
      echo "MOSEK failed: ${scenario}, seed=${seed}; see ${log_file}" >&2
      exit "${status}"
    fi
    echo "MOSEK complete: ${scenario}, seed=${seed} -> ${log_file}"
  done
done

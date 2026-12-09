#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
START="${START:-20040301-0000}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/experiments/abilene_6h}"
DEVICE="${DEVICE:-cuda:0}"

cd "${ROOT_DIR}"
INSTANCE_DIR="${OUT_DIR}/instances/${START}"
LOG_DIR="${OUT_DIR}"
if [[ "${START}" != "20040301-0000" ]]; then
  LOG_DIR="${OUT_DIR}/${START}"
fi
mkdir -p "${INSTANCE_DIR}" "${LOG_DIR}"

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
SOLVER=pdhg_warm_start

elapsed_seconds() {
  awk -v start="$1" -v end="$2" 'BEGIN { printf "%.6f", (end - start) / 1000000000 }'
}

for spec in "${FACTORS[@]}"; do
  IFS=: read -r factor scenario <<< "${spec}"
  for seed in "${SEEDS[@]}"; do
    problem="${INSTANCE_DIR}/${factor}-seed=${seed}.npz"
    log_file="${LOG_DIR}/${scenario}-seed=${seed}-${SOLVER}-fastcheck.txt"

    if [[ ! -f "${problem}" ]]; then
      # Publish the NPZ only after it is complete so both runners can share it.
      (
        pending_problem="$(mktemp "${problem%.npz}.XXXXXX.npz")"
        trap 'rm -f -- "${pending_problem}"' EXIT
        "${PYTHON_BIN}" TV-PDHG/cold_start_main.py \
          --start "${START}" --factor "${factor}" --seed "${seed}" \
          --output "${pending_problem}" --build-only > /dev/null
        mv -f -- "${pending_problem}" "${problem}"
      )
    fi

    cmd=("${PYTHON_BIN}" TV-PDHG/rapdhg_warm_start_tv.py --problem "${problem}" --device "${DEVICE}" --verbose)
    status=0
    (
      echo "BEGIN PDHG FASTCHECK ROUND 1/1 | scenario=${scenario} | seed=${seed} | $(date -Iseconds)"
      echo "CONFIG start=${START} factor=${factor} solver=${SOLVER} device=${DEVICE} warmup_rounds=0"
      printf 'COMMAND:'
      printf ' %q' "${cmd[@]}"
      printf '\n'
      start_time="$(date +%s%N)"
      status=0
      "${cmd[@]}" || status=$?
      echo "RUN_TOTAL_TIME_SEC: $(elapsed_seconds "${start_time}" "$(date +%s%N)")"
      echo "RUN_EXIT_STATUS: ${status}"
      echo "END PDHG FASTCHECK ROUND 1/1 | scenario=${scenario} | seed=${seed} | status=${status} | $(date -Iseconds)"
      exit "${status}"
    ) 2>&1 | tee -- "${log_file}" || status=$?

    if (( status != 0 )); then
      echo "PDHG fastcheck failed: ${scenario}, seed=${seed}; see ${log_file}" >&2
      exit "${status}"
    fi
    echo "PDHG fastcheck complete: ${scenario}, seed=${seed} -> ${log_file}"
  done
done

#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-"${ROOT_DIR}/experiments/sensitivity_b_warm"}"
LOG_DIR="${LOG_DIR:-"${OUT_DIR}/logs"}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-pdpd}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"
DTYPE="${DTYPE:-float64}"
SCALE="${SCALE:-300.0}"
RESIDUAL_MODE="${RESIDUAL_MODE:-abs}"
SEED="${SEED:-1}"
ROUNDS="${ROUNDS:-11}"
RUN_REFERENCE="${RUN_REFERENCE:-1}"
RUN_PDHG="${RUN_PDHG:-1}"
RUN_WARM_START="${RUN_WARM_START:-1}"
RUN_COLD_START="${RUN_COLD_START:-0}"
APPEND_LOGS="${APPEND_LOGS:-0}"
LOCAL_GUROBI_ROOT="${LOCAL_GUROBI_ROOT:-/home/qidong/gurobi1300}"

DEFAULT_CASES=(
  "small:200:10:200"
  "medium:500:20:500"
  "large:1000:20:1000"
)
DEFAULT_BATCH_LIST="1 5 20"

if [[ -n "${CASE_LIST:-}" ]]; then
  read -r -a CASES <<< "${CASE_LIST}"
else
  CASES=("${DEFAULT_CASES[@]}")
fi

read -r -a BATCH_VALUES <<< "${BATCH_LIST:-${DEFAULT_BATCH_LIST}}"
if [[ -n "${ROUND_LIST:-}" ]]; then
  read -r -a ROUND_VALUES <<< "${ROUND_LIST}"
else
  ROUND_VALUES=($(seq 0 "$((ROUNDS - 1))"))
fi

if [[ "${SKIP_CONDA_ACTIVATE:-0}" != "1" && "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV_NAME}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
    # shellcheck source=/dev/null
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV_NAME}"
  else
    echo "conda not found; continuing with ${PYTHON_BIN}" >&2
  fi
fi

if [[ -z "${GRB_LICENSE_FILE:-}" && -f "${LOCAL_GUROBI_ROOT}/gurobi.lic" ]]; then
  export GRB_LICENSE_FILE="${LOCAL_GUROBI_ROOT}/gurobi.lic"
fi

if [[ -z "${GUROBI_HOME:-}" && -d "${LOCAL_GUROBI_ROOT}/linux64" ]]; then
  export GUROBI_HOME="${LOCAL_GUROBI_ROOT}/linux64"
fi

if [[ -n "${GUROBI_HOME:-}" ]]; then
  if [[ -d "${GUROBI_HOME}/bin" ]]; then
    export PATH="${GUROBI_HOME}/bin:${PATH}"
  fi
  if [[ -d "${GUROBI_HOME}/lib" ]]; then
    if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
      export LD_LIBRARY_PATH="${GUROBI_HOME}/lib:${LD_LIBRARY_PATH}"
    else
      export LD_LIBRARY_PATH="${GUROBI_HOME}/lib"
    fi
  fi
fi

mkdir -p "${LOG_DIR}"
cd "${ROOT_DIR}"

elapsed_seconds() {
  local start_ns="$1"
  local end_ns="$2"
  awk -v s="${start_ns}" -v e="${end_ns}" 'BEGIN { printf "%.6f", (e - s) / 1000000000 }'
}

run_reference_solution() {
  local reference_log="${LOG_DIR}/reference_solution.txt"
  : > "${reference_log}"

  for case_spec in "${CASES[@]}"; do
    IFS=":" read -r case_name N k K <<< "${case_spec}"
    {
      echo "========== BEGIN reference case=${case_name} N=${N} k=${k} K=${K} seed=${SEED} timestamp=$(date -Iseconds) =========="
      start_ns="$(date +%s%N)"
      set +e
      "${PYTHON_BIN}" PDHG/gurobi_main.py \
        --N "${N}" \
        --k "${k}" \
        --K "${K}" \
        --seed "${SEED}" \
        --scale "${SCALE}" \
        --mode penalty \
        --quiet
      status="$?"
      set -e
      end_ns="$(date +%s%N)"
      echo "REFERENCE_TOTAL_TIME_SEC: $(elapsed_seconds "${start_ns}" "${end_ns}")"
      echo "REFERENCE_EXIT_STATUS: ${status}"
      echo "========== END reference case=${case_name} N=${N} k=${k} K=${K} seed=${SEED} status=${status} timestamp=$(date -Iseconds) =========="
      echo
    } >> "${reference_log}" 2>&1

    if [[ "${status}" -ne 0 ]]; then
      echo "Reference solve failed for case=${case_name}; see ${reference_log}" >&2
      exit "${status}"
    fi
  done
}

run_pdhg_round() {
  local log_file="$1"
  local start_type="$2"
  local batches="$3"
  local case_name="$4"
  local N="$5"
  local k="$6"
  local K="$7"
  local measured_round="$8"
  local run_args=(
    PDHG/main.py
    --N "${N}"
    --k "${k}"
    --K "${K}"
    --seed "${SEED}"
    --scale "${SCALE}"
    --dtype "${DTYPE}"
    --device "${DEVICE}"
  )
  if [[ "${start_type}" == "warm" ]]; then
    run_args+=(--warm-start true --batches "${batches}")
  else
    run_args+=(--no-warm-start)
  fi
  run_args+=("--${RESIDUAL_MODE}-res")

  {
    echo "========== BEGIN sensitivity_b_warm case=${case_name} N=${N} k=${k} K=${K} seed=${SEED} batches=${batches} measured_round=${measured_round} start_type=${start_type} timestamp=$(date -Iseconds) =========="
    start_ns="$(date +%s%N)"
    set +e
    "${PYTHON_BIN}" "${run_args[@]}"
    status="$?"
    set -e
    end_ns="$(date +%s%N)"
    echo "RUN_TOTAL_TIME_SEC: $(elapsed_seconds "${start_ns}" "${end_ns}")"
    echo "RUN_EXIT_STATUS: ${status}"
    echo "========== END sensitivity_b_warm case=${case_name} N=${N} k=${k} K=${K} seed=${SEED} batches=${batches} measured_round=${measured_round} start_type=${start_type} status=${status} timestamp=$(date -Iseconds) =========="
    echo
  } >> "${log_file}" 2>&1

  if [[ "${status}" -ne 0 ]]; then
    echo "PDHG run failed: start_type=${start_type}, batches=${batches}, case=${case_name}, measured_round=${measured_round}; see ${log_file}" >&2
    exit "${status}"
  fi
}

if [[ "${RUN_REFERENCE}" == "1" ]]; then
  run_reference_solution
fi

if [[ "${RUN_PDHG}" == "1" ]]; then
  if [[ "${RUN_WARM_START}" == "1" ]]; then
    for batches in "${BATCH_VALUES[@]}"; do
      log_file="${LOG_DIR}/batches=${batches}.txt"
      if [[ "${APPEND_LOGS}" != "1" ]]; then
        : > "${log_file}"
      fi

      for case_spec in "${CASES[@]}"; do
        IFS=":" read -r case_name N k K <<< "${case_spec}"
        for round in "${ROUND_VALUES[@]}"; do
          run_pdhg_round "${log_file}" "warm" "${batches}" "${case_name}" "${N}" "${k}" "${K}" "${round}"
        done
      done
    done
  fi

  if [[ "${RUN_COLD_START}" == "1" ]]; then
    log_file="${LOG_DIR}/cold_start.txt"
    if [[ "${APPEND_LOGS}" != "1" ]]; then
      : > "${log_file}"
    fi

    for case_spec in "${CASES[@]}"; do
      IFS=":" read -r case_name N k K <<< "${case_spec}"
      for round in "${ROUND_VALUES[@]}"; do
        run_pdhg_round "${log_file}" "cold" "0" "${case_name}" "${N}" "${k}" "${K}" "${round}"
      done
    done
  fi
fi

"${PYTHON_BIN}" scripts/collect_sensitivity_b_warm.py --input-dir "${LOG_DIR}" --output-dir "${OUT_DIR}"

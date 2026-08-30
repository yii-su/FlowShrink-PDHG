#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-"${ROOT_DIR}/experiments/sndlib_pretest"}"
LOG_DIR="${LOG_DIR:-"${OUT_DIR}/logs"}"
TABLE_DIR="${TABLE_DIR:-"${OUT_DIR}/tables"}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-pdpd}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"
DTYPE="${DTYPE:-float64}"
SCALE="${SCALE:-300.0}"
RESIDUAL_MODE="${RESIDUAL_MODE:-abs}"
SEED="${SEED:-1}"
WARM_BATCHES="${WARM_BATCHES:-10}"
MEASURED_ROUNDS="${MEASURED_ROUNDS:-5}"
RUN_PROTOCOL="${RUN_PROTOCOL:-1}"
RUN_REFERENCE="${RUN_REFERENCE:-1}"
RUN_PDHG="${RUN_PDHG:-1}"
RUN_SMOKE="${RUN_SMOKE:-1}"
APPEND_LOGS="${APPEND_LOGS:-0}"
LOCAL_GUROBI_ROOT="${LOCAL_GUROBI_ROOT:-/home/qidong/gurobi1300}"

DEFAULT_CASES=(
  "sndlib-abilene:data/sndlib-abilene.txt:12"
  "sndlib-germany50:data/sndlib-germany50.txt:50"
  "sndlib-newyork:data/sndlib-newyork.txt:16"
)

if [[ -n "${CASE_LIST:-}" ]]; then
  read -r -a CASES <<< "${CASE_LIST}"
else
  CASES=("${DEFAULT_CASES[@]}")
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

mkdir -p "${LOG_DIR}" "${TABLE_DIR}"
cd "${ROOT_DIR}"

elapsed_seconds() {
  local start_ns="$1"
  local end_ns="$2"
  awk -v s="${start_ns}" -v e="${end_ns}" 'BEGIN { printf "%.6f", (e - s) / 1000000000 }'
}

run_protocol_validation() {
  if [[ "${RUN_PROTOCOL}" != "1" ]]; then
    return 0
  fi

  "${PYTHON_BIN}" scripts/collect_sndlib_pretest.py \
    --validate-only \
    --output-dir "${OUT_DIR}" \
    --case-specs "${CASES[@]}"
}

run_pdhg_round() {
  local log_file="$1"
  local phase="$2"
  local start_type="$3"
  local case_name="$4"
  local sndlib_path="$5"
  local commodities="$6"
  local round_label="$7"
  local batches="$8"
  local run_args=(
    PDHG/main.py
    --sndlib "${sndlib_path}"
    --sndlib-commodities "${commodities}"
    --seed "${SEED}"
    --scale "${SCALE}"
    --dtype "${DTYPE}"
    --device "${DEVICE}"
    --${RESIDUAL_MODE}-res
  )

  if [[ "${start_type}" == "warm" ]]; then
    run_args+=(--warm-start true --batches "${batches}")
  else
    run_args+=(--no-warm-start)
  fi

  {
    echo "========== BEGIN sndlib_pretest case=${case_name} path=${sndlib_path} commodities=${commodities} seed=${SEED} start_type=${start_type} batches=${batches} phase=${phase} round=${round_label} timestamp=$(date -Iseconds) =========="
    start_ns="$(date +%s%N)"
    set +e
    "${PYTHON_BIN}" "${run_args[@]}"
    status="$?"
    set -e
    end_ns="$(date +%s%N)"
    echo "RUN_TOTAL_TIME_SEC: $(elapsed_seconds "${start_ns}" "${end_ns}")"
    echo "RUN_EXIT_STATUS: ${status}"
    echo "========== END sndlib_pretest case=${case_name} path=${sndlib_path} commodities=${commodities} seed=${SEED} start_type=${start_type} batches=${batches} phase=${phase} round=${round_label} status=${status} timestamp=$(date -Iseconds) =========="
    echo
  } >> "${log_file}" 2>&1
}

run_reference_case() {
  local log_file="$1"
  local case_name="$2"
  local sndlib_path="$3"
  local commodities="$4"
  {
    echo "========== BEGIN sndlib_reference case=${case_name} path=${sndlib_path} commodities=${commodities} seed=${SEED} timestamp=$(date -Iseconds) =========="
    start_ns="$(date +%s%N)"
    set +e
    "${PYTHON_BIN}" PDHG/gurobi_main.py \
      --sndlib "${sndlib_path}" \
      --sndlib-commodities "${commodities}" \
      --seed "${SEED}" \
      --scale "${SCALE}" \
      --mode penalty \
      --quiet
    status="$?"
    set -e
    end_ns="$(date +%s%N)"
    echo "REFERENCE_TOTAL_TIME_SEC: $(elapsed_seconds "${start_ns}" "${end_ns}")"
    echo "REFERENCE_EXIT_STATUS: ${status}"
    echo "========== END sndlib_reference case=${case_name} path=${sndlib_path} commodities=${commodities} seed=${SEED} status=${status} timestamp=$(date -Iseconds) =========="
    echo
  } >> "${log_file}" 2>&1
}

if [[ "${RUN_PROTOCOL}" == "1" ]]; then
  run_protocol_validation
fi

if [[ "${RUN_PDHG}" == "1" ]]; then
  for case_spec in "${CASES[@]}"; do
    IFS=":" read -r case_name sndlib_path commodities <<< "${case_spec}"
    log_file="${LOG_DIR}/pdhg-warm-start-pretest-${case_name}-seed=${SEED}-batches=${WARM_BATCHES}.txt"
    if [[ "${APPEND_LOGS}" != "1" ]]; then
      : > "${log_file}"
    fi
    if [[ "${RUN_SMOKE}" == "1" ]]; then
      run_pdhg_round "${log_file}" "smoke" "warm" "${case_name}" "${sndlib_path}" "${commodities}" "smoke" "${WARM_BATCHES}"
    fi
    for round in $(seq 1 "${MEASURED_ROUNDS}"); do
      run_pdhg_round "${log_file}" "measured" "warm" "${case_name}" "${sndlib_path}" "${commodities}" "${round}" "${WARM_BATCHES}"
    done

    log_file="${LOG_DIR}/pdhg-cold-start-pretest-${case_name}-seed=${SEED}.txt"
    if [[ "${APPEND_LOGS}" != "1" ]]; then
      : > "${log_file}"
    fi
    if [[ "${RUN_SMOKE}" == "1" ]]; then
      run_pdhg_round "${log_file}" "smoke" "cold" "${case_name}" "${sndlib_path}" "${commodities}" "smoke" "0"
    fi
    for round in $(seq 1 "${MEASURED_ROUNDS}"); do
      run_pdhg_round "${log_file}" "measured" "cold" "${case_name}" "${sndlib_path}" "${commodities}" "${round}" "0"
    done
  done
fi

if [[ "${RUN_REFERENCE}" == "1" ]]; then
  for case_spec in "${CASES[@]}"; do
    IFS=":" read -r case_name sndlib_path commodities <<< "${case_spec}"
    log_file="${LOG_DIR}/gurobi-pretest-${case_name}-seed=${SEED}.txt"
    if [[ "${APPEND_LOGS}" != "1" ]]; then
      : > "${log_file}"
    fi
    run_reference_case "${log_file}" "${case_name}" "${sndlib_path}" "${commodities}"
  done
fi

"${PYTHON_BIN}" scripts/collect_sndlib_pretest.py \
  --input-dir "${LOG_DIR}" \
  --output-dir "${OUT_DIR}" \
  --case-specs "${CASES[@]}" \
  --warm-batches "${WARM_BATCHES}" \
  --measured-rounds "${MEASURED_ROUNDS}"

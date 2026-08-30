#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-"${ROOT_DIR}/experiments/sndlib_formal"}"
LOG_DIR="${LOG_DIR:-"${OUT_DIR}/logs"}"
TABLE_DIR="${TABLE_DIR:-"${OUT_DIR}/tables"}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-pdpd}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SCALE="${SCALE:-300.0}"
SEED_LIST="${SEED_LIST:-2 3}"
COLLECT_SEED_LIST="${COLLECT_SEED_LIST:-1 2 3}"
REFERENCE_CSV="${REFERENCE_CSV:-experiments/sndlib_pretest/reference_objectives.csv}"
APPEND_LOGS="${APPEND_LOGS:-0}"
RUN_COLLECT="${RUN_COLLECT:-1}"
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

read -r -a SEEDS <<< "${SEED_LIST}"
read -r -a COLLECT_SEEDS <<< "${COLLECT_SEED_LIST}"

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

run_reference_case() {
  local case_name="$1"
  local sndlib_path="$2"
  local commodities="$3"
  local seed="$4"
  local log_file="${LOG_DIR}/gurobi-formal-reference-${case_name}-seed=${seed}.txt"

  if [[ "${APPEND_LOGS}" != "1" ]]; then
    : > "${log_file}"
  fi

  {
    echo "========== BEGIN sndlib_reference_formal case=${case_name} path=${sndlib_path} commodities=${commodities} seed=${seed} timestamp=$(date -Iseconds) =========="
    start_ns="$(date +%s%N)"
    set +e
    "${PYTHON_BIN}" PDHG/gurobi_main.py \
      --sndlib "${sndlib_path}" \
      --sndlib-commodities "${commodities}" \
      --seed "${seed}" \
      --scale "${SCALE}" \
      --mode penalty \
      --quiet
    status="$?"
    set -e
    end_ns="$(date +%s%N)"
    echo "REFERENCE_TOTAL_TIME_SEC: $(elapsed_seconds "${start_ns}" "${end_ns}")"
    echo "REFERENCE_EXIT_STATUS: ${status}"
    echo "========== END sndlib_reference_formal case=${case_name} path=${sndlib_path} commodities=${commodities} seed=${seed} status=${status} timestamp=$(date -Iseconds) =========="
    echo
  } >> "${log_file}" 2>&1

  if [[ "${status}" -ne 0 ]]; then
    echo "Gurobi reference failed: case=${case_name}, seed=${seed}; see ${log_file}" >&2
    return "${status}"
  fi
}

for seed in "${SEEDS[@]}"; do
  for case_spec in "${CASES[@]}"; do
    IFS=":" read -r case_name sndlib_path commodities <<< "${case_spec}"
    run_reference_case "${case_name}" "${sndlib_path}" "${commodities}" "${seed}"
  done
done

if [[ "${RUN_COLLECT}" == "1" ]]; then
  "${PYTHON_BIN}" scripts/collect_sndlib_formal.py \
    --input-dir "${LOG_DIR}" \
    --output-dir "${OUT_DIR}" \
    --case-specs "${CASES[@]}" \
    --seeds "${COLLECT_SEEDS[@]}" \
    --reference-csv "${REFERENCE_CSV}" \
    --fail-on-validation-error
fi

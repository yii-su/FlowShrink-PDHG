#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-"${ROOT_DIR}/experiments/sndlib_formal"}"
LOG_DIR="${LOG_DIR:-"${OUT_DIR}/logs"}"
TABLE_DIR="${TABLE_DIR:-"${OUT_DIR}/tables"}"
PDHG_CONDA_ENV_NAME="${PDHG_CONDA_ENV_NAME:-pdpd}"
MPAX_CONDA_ENV_NAME="${MPAX_CONDA_ENV_NAME:-mpax_env}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"
DTYPE="${DTYPE:-float64}"
SCALE="${SCALE:-300.0}"
RESIDUAL_MODE="${RESIDUAL_MODE:-abs}"
SEED_LIST="${SEED_LIST:-1 2 3}"
WARM_BATCHES="${WARM_BATCHES:-10}"
WARMUP_ROUNDS="${WARMUP_ROUNDS:-1}"
MEASURED_ROUNDS="${MEASURED_ROUNDS:-10}"
RUN_PROTOCOL="${RUN_PROTOCOL:-1}"
RUN_ENV_PROBES="${RUN_ENV_PROBES:-1}"
RUN_PDHG="${RUN_PDHG:-1}"
RUN_MPAX="${RUN_MPAX:-1}"
RUN_COLLECT="${RUN_COLLECT:-1}"
APPEND_LOGS="${APPEND_LOGS:-0}"
REFERENCE_CSV="${REFERENCE_CSV:-experiments/sndlib_pretest/reference_objectives.csv}"
LOCAL_GUROBI_ROOT="${LOCAL_GUROBI_ROOT:-/home/qidong/gurobi1300}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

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

CONDA_READY=0

ensure_conda() {
  if [[ "${SKIP_CONDA_ACTIVATE:-0}" == "1" ]]; then
    return 0
  fi
  if [[ "${CONDA_READY}" == "1" ]]; then
    return 0
  fi
  if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
    # shellcheck source=/dev/null
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    CONDA_READY=1
  else
    echo "conda not found; continuing with ${PYTHON_BIN}" >&2
  fi
}

activate_env() {
  local env_name="$1"
  if [[ "${SKIP_CONDA_ACTIVATE:-0}" == "1" ]]; then
    return 0
  fi
  ensure_conda
  if [[ "${CONDA_READY}" == "1" && "${CONDA_DEFAULT_ENV:-}" != "${env_name}" ]]; then
    conda activate "${env_name}"
  fi
}

elapsed_seconds() {
  local start_ns="$1"
  local end_ns="$2"
  awk -v s="${start_ns}" -v e="${end_ns}" 'BEGIN { printf "%.6f", (e - s) / 1000000000 }'
}

run_env_probes() {
  if [[ "${RUN_ENV_PROBES}" != "1" ]]; then
    return 0
  fi

  local log_file="${LOG_DIR}/env-probes.txt"
  if [[ "${APPEND_LOGS}" != "1" ]]; then
    : > "${log_file}"
  fi

  activate_env "${PDHG_CONDA_ENV_NAME}"
  local status
  {
    echo "========== BEGIN sndlib_formal_env_probe env=${PDHG_CONDA_ENV_NAME} target=pdhg device=${DEVICE} timestamp=$(date -Iseconds) =========="
    set +e
    DEVICE="${DEVICE}" "${PYTHON_BIN}" -c 'import os, sys, torch; device = os.environ.get("DEVICE", ""); print("TORCH_VERSION:", torch.__version__); print("TORCH_CUDA_AVAILABLE:", torch.cuda.is_available()); print("TORCH_CUDA_DEVICE_COUNT:", torch.cuda.device_count()); sys.exit(1 if device.startswith("cuda") and not torch.cuda.is_available() else 0)'
    status="$?"
    set -e
    echo "PROBE_EXIT_STATUS: ${status}"
    echo "========== END sndlib_formal_env_probe env=${PDHG_CONDA_ENV_NAME} target=pdhg status=${status} timestamp=$(date -Iseconds) =========="
    echo
  } >> "${log_file}" 2>&1
  if [[ "${status}" -ne 0 ]]; then
    return "${status}"
  fi

  activate_env "${MPAX_CONDA_ENV_NAME}"
  {
    echo "========== BEGIN sndlib_formal_env_probe env=${MPAX_CONDA_ENV_NAME} target=mpax timestamp=$(date -Iseconds) =========="
    set +e
    "${PYTHON_BIN}" -c 'import jax, mpax; print("JAX_VERSION:", jax.__version__); print("JAX_DEVICES:", jax.devices())'
    status="$?"
    set -e
    echo "PROBE_EXIT_STATUS: ${status}"
    echo "========== END sndlib_formal_env_probe env=${MPAX_CONDA_ENV_NAME} target=mpax status=${status} timestamp=$(date -Iseconds) =========="
    echo
  } >> "${log_file}" 2>&1
  if [[ "${status}" -ne 0 ]]; then
    return "${status}"
  fi
}

run_protocol_validation() {
  if [[ "${RUN_PROTOCOL}" != "1" ]]; then
    return 0
  fi
  activate_env "${PDHG_CONDA_ENV_NAME}"
  "${PYTHON_BIN}" scripts/collect_sndlib_formal.py \
    --validate-only \
    --fail-on-validation-error \
    --output-dir "${OUT_DIR}" \
    --case-specs "${CASES[@]}" \
    --seeds "${SEEDS[@]}"
}

run_pdhg_round() {
  local log_file="$1"
  local phase="$2"
  local start_type="$3"
  local case_name="$4"
  local sndlib_path="$5"
  local commodities="$6"
  local seed="$7"
  local round_label="$8"
  local batches="$9"
  local run_args=(
    PDHG/main.py
    --sndlib "${sndlib_path}"
    --sndlib-commodities "${commodities}"
    --seed "${seed}"
    --scale "${SCALE}"
    --dtype "${DTYPE}"
    --device "${DEVICE}"
    --"${RESIDUAL_MODE}"-res
  )

  if [[ "${start_type}" == "warm" ]]; then
    run_args+=(--warm-start true --batches "${batches}")
  else
    run_args+=(--no-warm-start)
  fi

  {
    echo "========== BEGIN sndlib_pdhg_formal case=${case_name} path=${sndlib_path} commodities=${commodities} seed=${seed} start_type=${start_type} batches=${batches} phase=${phase} round=${round_label} timestamp=$(date -Iseconds) =========="
    start_ns="$(date +%s%N)"
    set +e
    "${PYTHON_BIN}" "${run_args[@]}"
    status="$?"
    set -e
    end_ns="$(date +%s%N)"
    echo "RUN_TOTAL_TIME_SEC: $(elapsed_seconds "${start_ns}" "${end_ns}")"
    echo "RUN_EXIT_STATUS: ${status}"
    echo "========== END sndlib_pdhg_formal case=${case_name} path=${sndlib_path} commodities=${commodities} seed=${seed} start_type=${start_type} batches=${batches} phase=${phase} round=${round_label} status=${status} timestamp=$(date -Iseconds) =========="
    echo
  } >> "${log_file}" 2>&1

  if [[ "${status}" -ne 0 ]]; then
    echo "PDHG run failed: case=${case_name}, seed=${seed}, start_type=${start_type}, phase=${phase}, round=${round_label}; see ${log_file}" >&2
  fi
}

run_mpax_round() {
  local log_file="$1"
  local phase="$2"
  local case_name="$3"
  local sndlib_path="$4"
  local commodities="$5"
  local seed="$6"
  local round_label="$7"

  {
    echo "========== BEGIN sndlib_mpax_formal case=${case_name} path=${sndlib_path} commodities=${commodities} seed=${seed} phase=${phase} round=${round_label} timestamp=$(date -Iseconds) =========="
    start_ns="$(date +%s%N)"
    set +e
    "${PYTHON_BIN}" MPAX/main.py \
      --sndlib "${sndlib_path}" \
      --sndlib-commodities "${commodities}" \
      --seed "${seed}" \
      --scale "${SCALE}"
    status="$?"
    set -e
    end_ns="$(date +%s%N)"
    echo "RUN_TOTAL_TIME_SEC: $(elapsed_seconds "${start_ns}" "${end_ns}")"
    echo "RUN_EXIT_STATUS: ${status}"
    echo "========== END sndlib_mpax_formal case=${case_name} path=${sndlib_path} commodities=${commodities} seed=${seed} phase=${phase} round=${round_label} status=${status} timestamp=$(date -Iseconds) =========="
    echo
  } >> "${log_file}" 2>&1

  if [[ "${status}" -ne 0 ]]; then
    echo "MPAX run failed: case=${case_name}, seed=${seed}, phase=${phase}, round=${round_label}; see ${log_file}" >&2
  fi
}

run_pdhg_experiments() {
  if [[ "${RUN_PDHG}" != "1" ]]; then
    return 0
  fi
  activate_env "${PDHG_CONDA_ENV_NAME}"
  for seed in "${SEEDS[@]}"; do
    for case_spec in "${CASES[@]}"; do
      IFS=":" read -r case_name sndlib_path commodities <<< "${case_spec}"

      local warm_log="${LOG_DIR}/pdhg-warm-formal-${case_name}-seed=${seed}-batches=${WARM_BATCHES}.txt"
      if [[ "${APPEND_LOGS}" != "1" ]]; then
        : > "${warm_log}"
      fi
      if [[ "${WARMUP_ROUNDS}" -gt 0 ]]; then
        for round in $(seq 0 "$((WARMUP_ROUNDS - 1))"); do
          run_pdhg_round "${warm_log}" "warmup" "warm" "${case_name}" "${sndlib_path}" "${commodities}" "${seed}" "${round}" "${WARM_BATCHES}"
        done
      fi
      for round in $(seq 1 "${MEASURED_ROUNDS}"); do
        run_pdhg_round "${warm_log}" "measured" "warm" "${case_name}" "${sndlib_path}" "${commodities}" "${seed}" "${round}" "${WARM_BATCHES}"
      done

      local cold_log="${LOG_DIR}/pdhg-cold-formal-${case_name}-seed=${seed}.txt"
      if [[ "${APPEND_LOGS}" != "1" ]]; then
        : > "${cold_log}"
      fi
      if [[ "${WARMUP_ROUNDS}" -gt 0 ]]; then
        for round in $(seq 0 "$((WARMUP_ROUNDS - 1))"); do
          run_pdhg_round "${cold_log}" "warmup" "cold" "${case_name}" "${sndlib_path}" "${commodities}" "${seed}" "${round}" "0"
        done
      fi
      for round in $(seq 1 "${MEASURED_ROUNDS}"); do
        run_pdhg_round "${cold_log}" "measured" "cold" "${case_name}" "${sndlib_path}" "${commodities}" "${seed}" "${round}" "0"
      done
    done
  done
}

run_mpax_experiments() {
  if [[ "${RUN_MPAX}" != "1" ]]; then
    return 0
  fi
  activate_env "${MPAX_CONDA_ENV_NAME}"
  for seed in "${SEEDS[@]}"; do
    for case_spec in "${CASES[@]}"; do
      IFS=":" read -r case_name sndlib_path commodities <<< "${case_spec}"
      local log_file="${LOG_DIR}/mpax-formal-${case_name}-seed=${seed}.txt"
      if [[ "${APPEND_LOGS}" != "1" ]]; then
        : > "${log_file}"
      fi
      if [[ "${WARMUP_ROUNDS}" -gt 0 ]]; then
        for round in $(seq 0 "$((WARMUP_ROUNDS - 1))"); do
          run_mpax_round "${log_file}" "warmup" "${case_name}" "${sndlib_path}" "${commodities}" "${seed}" "${round}"
        done
      fi
      for round in $(seq 1 "${MEASURED_ROUNDS}"); do
        run_mpax_round "${log_file}" "measured" "${case_name}" "${sndlib_path}" "${commodities}" "${seed}" "${round}"
      done
    done
  done
}

collect_outputs() {
  if [[ "${RUN_COLLECT}" != "1" ]]; then
    return 0
  fi
  activate_env "${PDHG_CONDA_ENV_NAME}"
  "${PYTHON_BIN}" scripts/collect_sndlib_formal.py \
    --input-dir "${LOG_DIR}" \
    --output-dir "${OUT_DIR}" \
    --case-specs "${CASES[@]}" \
    --seeds "${SEEDS[@]}" \
    --warm-batches "${WARM_BATCHES}" \
    --measured-rounds "${MEASURED_ROUNDS}" \
    --reference-csv "${REFERENCE_CSV}"
}

run_env_probes
run_protocol_validation
run_pdhg_experiments
run_mpax_experiments
collect_outputs

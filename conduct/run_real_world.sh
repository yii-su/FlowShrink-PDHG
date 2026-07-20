#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-$ROOT_DIR/results}"
PYTHON_BIN="${PYTHON_BIN:-python}"

PDHG_ENV="${PDHG_ENV:-pdmcf}"
MPAX_ENV="${MPAX_ENV:-jaxnew}"
CONVERT_ENV="${CONVERT_ENV:-$PDHG_ENV}"
USE_CONDA="${USE_CONDA:-1}"

DEVICE="${DEVICE:-cuda:0}"
DTYPE="${DTYPE:-float64}"
SCALE="${SCALE:-300}"
DEMAND_SCALE="${DEMAND_SCALE:-1.0}"
MAX_COMMODITIES="${MAX_COMMODITIES:-}"
ROUNDS="${ROUNDS:-6}"
WARMUP_ROUNDS="${WARMUP_ROUNDS:-1}"
MPAX_CUDA_VISIBLE_DEVICES="${MPAX_CUDA_VISIBLE_DEVICES:-0}"

COMMAND_TIMEOUT_SECONDS="${COMMAND_TIMEOUT_SECONDS:-}"
GUROBI_TIMEOUT_SECONDS="${GUROBI_TIMEOUT_SECONDS:-3600}"
GUROBI_QUIET="${GUROBI_QUIET:-1}"
TRUNCATE_RESULTS="${TRUNCATE_RESULTS:-0}"
SKIP_CONVERT="${SKIP_CONVERT:-0}"

RUN_PDHG_WARM="${RUN_PDHG_WARM:-1}"
RUN_PDHG_COLD="${RUN_PDHG_COLD:-1}"
RUN_MPAX="${RUN_MPAX:-1}"
RUN_GUROBI="${RUN_GUROBI:-1}"

DATASETS=(
  "siouxfalls data/siouxfalls_mcnf.npz"
  "anaheim data/anaheim_mcnf.npz"
  "chicago_sketch data/chicago_sketch_mcnf.npz"
)

timestamp() {
  date '+%Y-%m-%d %H:%M:%S %z'
}

conda_executable() {
  if [[ "$USE_CONDA" != "1" ]]; then
    return 1
  fi

  if [[ -n "${CONDA_EXE:-}" && -x "${CONDA_EXE}" ]]; then
    printf '%s' "$CONDA_EXE"
    return 0
  fi

  local conda_path
  conda_path="$(command -v conda 2>/dev/null || true)"
  if [[ -n "$conda_path" && "$conda_path" == /* && -x "$conda_path" ]]; then
    printf '%s' "$conda_path"
    return 0
  fi

  return 1
}

quote_command() {
  local quoted=()
  local arg
  for arg in "$@"; do
    quoted+=("$(printf '%q' "$arg")")
  done
  printf '%s' "${quoted[*]}"
}

display_command() {
  local env_name="$1"
  local timeout_seconds="$2"
  shift 2

  local cmd_text
  cmd_text="$(quote_command "$@")"
  if conda_executable >/dev/null; then
    cmd_text="conda run --no-capture-output -n $(printf '%q' "$env_name") $cmd_text"
  fi
  if [[ -n "$timeout_seconds" ]]; then
    cmd_text="timeout $(printf '%q' "$timeout_seconds") $cmd_text"
  fi
  printf '%s' "$cmd_text"
}

run_timed_command() {
  local env_name="$1"
  local timeout_seconds="$2"
  shift 2

  local conda_path
  if conda_path="$(conda_executable)"; then
    if [[ -n "$timeout_seconds" ]]; then
      if command -v timeout >/dev/null 2>&1; then
        timeout "$timeout_seconds" "$conda_path" run --no-capture-output -n "$env_name" "$@"
      else
        echo "WARNING: timeout command not found; running without timeout" >&2
        "$conda_path" run --no-capture-output -n "$env_name" "$@"
      fi
    else
      "$conda_path" run --no-capture-output -n "$env_name" "$@"
    fi
  else
    if [[ -n "$timeout_seconds" ]]; then
      if command -v timeout >/dev/null 2>&1; then
        timeout "$timeout_seconds" "$@"
      else
        echo "WARNING: timeout command not found; running without timeout" >&2
        "$@"
      fi
    else
      "$@"
    fi
  fi
}

initialize_result_file() {
  local result_file="$1"
  local label="$2"

  mkdir -p "$(dirname "$result_file")"
  if [[ "$TRUNCATE_RESULTS" == "1" ]]; then
    : > "$result_file"
  fi

  {
    printf '\n######## REAL_WORLD RUN START %s | %s ########\n' "$(timestamp)" "$label"
    printf 'ROUNDS=%s WARMUP_ROUNDS=%s SCALE=%s DEMAND_SCALE=%s MAX_COMMODITIES=%s\n' \
      "$ROUNDS" "$WARMUP_ROUNDS" "$SCALE" "$DEMAND_SCALE" "${MAX_COMMODITIES:-none}"
    printf 'DTYPE=%s DEVICE=%s PDHG_ENV=%s MPAX_ENV=%s CONVERT_ENV=%s USE_CONDA=%s MPAX_CUDA_VISIBLE_DEVICES=%s\n' \
      "$DTYPE" "$DEVICE" "$PDHG_ENV" "$MPAX_ENV" "$CONVERT_ENV" "$USE_CONDA" "${MPAX_CUDA_VISIBLE_DEVICES:-unset}"
  } >> "$result_file"
}

append_header() {
  local result_file="$1"
  local solver="$2"
  local phase="$3"
  local context="$4"
  local timeout_seconds="$5"
  local cmd_text="$6"

  {
    printf '\n===== START %s | solver=%s | %s =====\n' "$(timestamp)" "$solver" "$context"
    printf 'phase=%s\n' "$phase"
    printf 'timeout_seconds=%s\n' "${timeout_seconds:-none}"
    printf 'command=%s\n' "$cmd_text"
  } >> "$result_file"
}

append_footer() {
  local result_file="$1"
  local solver="$2"
  local context="$3"
  local status="$4"
  local elapsed_seconds="$5"

  {
    printf 'exit_status=%s\n' "$status"
    printf 'elapsed_seconds=%s\n' "$elapsed_seconds"
    printf '===== END %s | solver=%s | %s =====\n' "$(timestamp)" "$solver" "$context"
  } >> "$result_file"
}

run_one_round() {
  local result_file="$1"
  local solver="$2"
  local env_name="$3"
  local timeout_seconds="$4"
  local phase="$5"
  local context="$6"
  shift 6

  local start_epoch end_epoch elapsed status cmd_text tmp_file
  cmd_text="$(display_command "$env_name" "$timeout_seconds" "$@")"
  echo "[$(timestamp)] $phase | $solver | $context"
  start_epoch="$(date +%s)"

  if [[ "$phase" == "warmup" ]]; then
    tmp_file="$(mktemp "${TMPDIR:-/tmp}/flowshrink_${solver}_warmup.XXXXXX.log")"
    {
      printf '===== WARMUP START %s | solver=%s | %s =====\n' "$(timestamp)" "$solver" "$context"
      printf 'command=%s\n' "$cmd_text"
    } > "$tmp_file"

    run_timed_command "$env_name" "$timeout_seconds" "$@" >> "$tmp_file" 2>&1
    status=$?
    end_epoch="$(date +%s)"
    elapsed=$((end_epoch - start_epoch))

    if [[ "$status" -eq 124 ]]; then
      {
        printf '\n# WARMUP_TIMEOUT solver=%s %s timeout_seconds=%s elapsed_seconds=%s at=%s\n' \
          "$solver" "$context" "${timeout_seconds:-none}" "$elapsed" "$(timestamp)"
        printf '# Warm-up output retained at: %s\n' "$tmp_file"
      } >> "$result_file"
      echo "[$(timestamp)] warmup timeout; skipping remaining rounds for this case"
    elif [[ "$status" -ne 0 ]]; then
      {
        printf '\n# WARMUP_FAILED solver=%s %s exit_status=%s elapsed_seconds=%s at=%s\n' \
          "$solver" "$context" "$status" "$elapsed" "$(timestamp)"
        printf '# Warm-up output retained at: %s\n' "$tmp_file"
      } >> "$result_file"
      echo "[$(timestamp)] warmup failed with status $status; skipping remaining rounds for this case"
    else
      rm -f "$tmp_file"
    fi

    return "$status"
  fi

  append_header "$result_file" "$solver" "$phase" "$context" "$timeout_seconds" "$cmd_text"
  run_timed_command "$env_name" "$timeout_seconds" "$@" >> "$result_file" 2>&1
  status=$?
  end_epoch="$(date +%s)"
  elapsed=$((end_epoch - start_epoch))
  append_footer "$result_file" "$solver" "$context" "$status" "$elapsed"

  if [[ "$status" -eq 124 ]]; then
    echo "[$(timestamp)] timeout; skipping remaining rounds for this case"
  elif [[ "$status" -ne 0 ]]; then
    echo "[$(timestamp)] command failed with status $status; skipping remaining rounds for this case"
  fi

  return "$status"
}

run_solver_rounds() {
  local solver="$1"
  local result_file="$2"
  local env_name="$3"
  local timeout_seconds="$4"
  local context_prefix="$5"
  shift 5

  local round phase measured_round context status
  for round in $(seq 1 "$ROUNDS"); do
    if (( round <= WARMUP_ROUNDS )); then
      phase="warmup"
      context="$context_prefix round=$round warmup=true"
    else
      measured_round=$((round - WARMUP_ROUNDS))
      phase="record"
      context="$context_prefix round=$round measured_round=$measured_round"
    fi

    run_one_round "$result_file" "$solver" "$env_name" "$timeout_seconds" "$phase" "$context" "$@"
    status=$?
    if [[ "$status" -ne 0 ]]; then
      return "$status"
    fi
  done

  return 0
}

run_conversion() {
  local label="$1"
  shift

  local log_file="$RESULTS_DIR/real_world_conversion.txt"
  local cmd_text status start_epoch end_epoch elapsed
  cmd_text="$(display_command "$CONVERT_ENV" "" "$PYTHON_BIN" "$@")"

  if [[ "${CONVERSION_LOG_INITIALIZED:-0}" != "1" ]]; then
    initialize_result_file "$log_file" "conversion"
    CONVERSION_LOG_INITIALIZED=1
  fi
  {
    printf '\n===== START %s | conversion=%s =====\n' "$(timestamp)" "$label"
    printf 'command=%s\n' "$cmd_text"
  } >> "$log_file"

  echo "[$(timestamp)] convert | $label"
  start_epoch="$(date +%s)"
  run_timed_command "$CONVERT_ENV" "" "$PYTHON_BIN" "$@" >> "$log_file" 2>&1
  status=$?
  end_epoch="$(date +%s)"
  elapsed=$((end_epoch - start_epoch))

  {
    printf 'exit_status=%s\n' "$status"
    printf 'elapsed_seconds=%s\n' "$elapsed"
    printf '===== END %s | conversion=%s =====\n' "$(timestamp)" "$label"
  } >> "$log_file"

  if [[ "$status" -ne 0 ]]; then
    echo "[$(timestamp)] conversion failed for $label; see $log_file" >&2
    exit "$status"
  fi
}

if (( ROUNDS <= WARMUP_ROUNDS )); then
  echo "ROUNDS must be greater than WARMUP_ROUNDS" >&2
  exit 2
fi

mkdir -p "$RESULTS_DIR"
cd "$ROOT_DIR" || exit 1

if [[ "$SKIP_CONVERT" != "1" ]]; then
  run_conversion "siouxfalls" "scripts/convert_siouxfalls.py"
  run_conversion "anaheim" "scripts/convert_anaheim.py"
  run_conversion "chicago_sketch" "scripts/convert_chicago_sketch.py"
fi

for dataset_spec in "${DATASETS[@]}"; do
  read -r dataset data_path <<< "$dataset_spec"
  context="dataset=$dataset data=$data_path"

  common_data_args=(--data "$data_path" --scale "$SCALE" --demand-scale "$DEMAND_SCALE")
  if [[ -n "$MAX_COMMODITIES" ]]; then
    common_data_args+=(--max-commodities "$MAX_COMMODITIES")
  fi

  pdhg_warm_file="$RESULTS_DIR/PDHG_warm_start-${dataset}.txt"
  pdhg_cold_file="$RESULTS_DIR/PDHG_cold_start-${dataset}.txt"
  mpax_file="$RESULTS_DIR/MPAX-${dataset}.txt"
  gurobi_file="$RESULTS_DIR/Gurobi-${dataset}.txt"

  [[ "$RUN_PDHG_WARM" == "1" ]] && initialize_result_file "$pdhg_warm_file" "PDHG_warm_start dataset=$dataset"
  [[ "$RUN_PDHG_COLD" == "1" ]] && initialize_result_file "$pdhg_cold_file" "PDHG_cold_start dataset=$dataset"
  [[ "$RUN_MPAX" == "1" ]] && initialize_result_file "$mpax_file" "MPAX dataset=$dataset"
  [[ "$RUN_GUROBI" == "1" ]] && initialize_result_file "$gurobi_file" "Gurobi dataset=$dataset"

  if [[ "$RUN_PDHG_WARM" == "1" ]]; then
    run_solver_rounds "PDHG_warm_start" "$pdhg_warm_file" "$PDHG_ENV" "$COMMAND_TIMEOUT_SECONDS" "$context" \
      "$PYTHON_BIN" "PDHG/main.py" \
      "${common_data_args[@]}" --dtype "$DTYPE" --device "$DEVICE" --warm-start true --rel-res
  fi

  if [[ "$RUN_PDHG_COLD" == "1" ]]; then
    run_solver_rounds "PDHG_cold_start" "$pdhg_cold_file" "$PDHG_ENV" "$COMMAND_TIMEOUT_SECONDS" "$context" \
      "$PYTHON_BIN" "PDHG/main.py" \
      "${common_data_args[@]}" --dtype "$DTYPE" --device "$DEVICE" --warm-start false --rel-res
  fi

  if [[ "$RUN_MPAX" == "1" ]]; then
    mpax_args=("$PYTHON_BIN" "MPAX/main.py" "${common_data_args[@]}")
    if [[ -n "$MPAX_CUDA_VISIBLE_DEVICES" ]]; then
      mpax_args=(env "CUDA_VISIBLE_DEVICES=$MPAX_CUDA_VISIBLE_DEVICES" "${mpax_args[@]}")
    fi

    run_solver_rounds "MPAX" "$mpax_file" "$MPAX_ENV" "$COMMAND_TIMEOUT_SECONDS" "$context" \
      "${mpax_args[@]}"
  fi

  if [[ "$RUN_GUROBI" == "1" ]]; then
    gurobi_args=(
      "$PYTHON_BIN" "PDHG/gurobi_main.py"
      "${common_data_args[@]}" --mode penalty
    )
    if [[ "$GUROBI_QUIET" == "1" ]]; then
      gurobi_args+=(--quiet)
    fi

    run_solver_rounds "Gurobi" "$gurobi_file" "$PDHG_ENV" "$GUROBI_TIMEOUT_SECONDS" "$context" \
      "${gurobi_args[@]}"
  fi
done

echo "[$(timestamp)] real-world experiments finished"

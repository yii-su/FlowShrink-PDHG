#!/usr/bin/env bash

run_sndlib_fastcheck() {
  local dataset="$1" solver="$2"
  shift 2

  local default_start
  case "$dataset" in
    geant_18h) default_start=20050504-1530 ;;
    germany50_1h) default_start=20050215-0000 ;;
    *) printf 'Unknown dataset: %s\n' "$dataset" >&2; return 2 ;;
  esac

  local dry_run=0
  if [[ "${1:-}" == "--dry-run" ]]; then
    dry_run=1
    shift
  fi
  if (( $# > 0 )); then
    printf 'Usage: %s [--dry-run]; filter with FACTOR and SEED\n' "$0" >&2
    return 2
  fi

  local env_name=pdpd entrypoint log_suffix="${solver}-fastcheck"
  local -a solver_args
  case "$solver" in
    pdhg_cold_start)
      entrypoint=TV-PDHG/cold_start_main.py
      solver_args=(--device "${DEVICE:-cuda:0}" --verbose)
      ;;
    pdhg_warm_start)
      entrypoint=TV-PDHG/rapdhg_warm_start_tv.py
      solver_args=(--device "${DEVICE:-cuda:0}" --verbose)
      ;;
    mosek)
      entrypoint=TV-PDHG/mosek_main.py
      log_suffix=mosek
      solver_args=(--solver mosek --device cpu --verbose)
      ;;
    mpax)
      env_name=mpax_env
      entrypoint=TV-MPAX/main.py
      export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
      export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
      solver_args=(--device gpu --verbose)
      ;;
    *) printf 'Unknown solver: %s\n' "$solver" >&2; return 2 ;;
  esac
  if [[ "$solver" != mosek ]]; then
    solver_args+=(--eps-abs "${EPS_ABS:-1e-2}" --eps-rel "${EPS_REL:-1e-7}")
  fi
  env_name="${CONDA_ENV_NAME:-$env_name}"

  local root_dir start="${START:-$default_start}"
  root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  if [[ ! "$start" =~ ^[0-9]{8}-[0-9]{4}$ ]]; then
    printf 'START must use YYYYMMDD-HHMM: %s\n' "$start" >&2
    return 2
  fi
  local instance_dir="${root_dir}/experiments/${dataset}/instances/${start}"
  local log_dir="${OUT_DIR:-${root_dir}/experiments/${dataset}/distance/logs/${start}}"

  local -a factors=(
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

  # Check the full selection before launching a solver.
  local spec factor scenario seed problem
  local -a problems=() scenes=() seeds=()
  for spec in "${factors[@]}"; do
    IFS=: read -r factor scenario <<< "$spec"
    if [[ -n "${FACTOR:-}" && "$factor" != "$FACTOR" ]]; then
      continue
    fi
    for seed in 1 2 3; do
      if [[ -n "${SEED:-}" && "$seed" != "$SEED" ]]; then
        continue
      fi
      problem="${instance_dir}/${factor}-distance-seed=${seed}.npz"
      if [[ ! -f "$problem" || ! -r "$problem" ]]; then
        printf 'Missing or unreadable NPZ: %s\n' "$problem" >&2
        return 1
      fi
      problems+=("$problem")
      scenes+=("$scenario")
      seeds+=("$seed")
    done
  done
  if (( ${#problems[@]} == 0 )); then
    printf 'No matching instances: FACTOR=%s SEED=%s\n' "${FACTOR:-all}" "${SEED:-all}" >&2
    return 2
  fi

  local -a launcher=()
  if [[ "${SKIP_CONDA_ACTIVATE:-0}" != 1 && "${CONDA_DEFAULT_ENV:-}" != "$env_name" ]]; then
    if (( ! dry_run )) && ! command -v conda >/dev/null 2>&1; then
      printf 'conda not found; environment required: %s\n' "$env_name" >&2
      return 1
    fi
    launcher=(conda run --no-capture-output -n "$env_name")
  fi
  if (( ! dry_run )); then
    mkdir -p -- "$log_dir"
    log_dir="$(cd -- "$log_dir" && pwd)"
    cd -- "$root_dir"
  fi

  local i log_file status start_time end_time
  local -a cmd
  for i in "${!problems[@]}"; do
    problem="${problems[i]}"
    scenario="${scenes[i]}"
    seed="${seeds[i]}"
    log_file="${log_dir}/${scenario}-seed=${seed}-${log_suffix}.txt"
    cmd=("${launcher[@]}" "${PYTHON_BIN:-python}" -u "${root_dir}/${entrypoint}" --problem "$problem" "${solver_args[@]}")
    if (( dry_run )); then
      printf 'LOG: %s\n' "$log_file"
      printf 'COMMAND:'
      printf ' %q' "${cmd[@]}"
      printf '\n'
      continue
    fi

    if (
      echo "======================================================================"
      echo "BEGIN ${solver} ROUND 1/1 | scenario=${scenario} | seed=${seed} | $(date -Iseconds)"
      echo "CONFIG dataset=${dataset} start=${start} solver=${solver} environment=${env_name} travel_time_mode=distance CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
      printf 'COMMAND:'
      printf ' %q' "${cmd[@]}"
      printf '\n'
      echo "----------------------------------------------------------------------"
      start_time="$(date +%s%N)"
      status=0
      "${cmd[@]}" || status=$?
      end_time="$(date +%s%N)"
      awk -v start="$start_time" -v end="$end_time" \
        'BEGIN {printf "RUN_TOTAL_TIME_SEC: %.6f\n", (end - start) / 1000000000}'
      echo "RUN_EXIT_STATUS: ${status}"
      echo "END ${solver} ROUND 1/1 | scenario=${scenario} | seed=${seed} | status=${status} | $(date -Iseconds)"
      echo "======================================================================"
      exit "$status"
    ) 2>&1 | tee -- "$log_file"; then
      printf '%s complete: %s, seed=%s -> %s\n' "$solver" "$scenario" "$seed" "$log_file"
    else
      status=$?
      printf '%s failed: %s, seed=%s; see %s\n' "$solver" "$scenario" "$seed" "$log_file" >&2
      return "$status"
    fi
  done
}

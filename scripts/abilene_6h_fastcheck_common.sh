#!/usr/bin/env bash

activate_fastcheck_env() {
  local conda_env="$1"
  if [[ "${SKIP_CONDA_ACTIVATE:-0}" == "1" || "${CONDA_DEFAULT_ENV:-}" == "${conda_env}" ]]; then
    return
  fi
  if ! command -v conda >/dev/null 2>&1; then
    echo "conda not found; cannot activate ${conda_env}" >&2
    return 1
  fi
  local conda_base
  conda_base="$(conda info --base)"
  source "${conda_base}/etc/profile.d/conda.sh"
  conda activate "${conda_env}"
}

run_abilene_6h_fastcheck() {
  local solver="$1" round_label="$2" conda_env="${CONDA_ENV_NAME:-$3}" entrypoint="$4"
  shift 4
  local -a solver_args=("$@")
  if [[ "$solver" != mosek ]]; then
    solver_args+=(--eps-abs "${EPS_ABS:-1e-2}" --eps-rel "${EPS_REL:-1e-7}")
  fi
  local root_dir
  root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  local start="${START:-20040301-0000}"
  local instance_dir="${root_dir}/experiments/abilene_6h_distance785/instances/${start}"
  local log_dir="${OUT_DIR:-${root_dir}/experiments/abilene_6h/distance785}"
  if [[ "${start}" != "20040301-0000" ]]; then
    log_dir="${log_dir}/${start}"
  fi
  local log_suffix="${solver}-fastcheck"
  if [[ "${solver}" == "mosek" ]]; then
    log_suffix=mosek
  fi

  # Map NPZ factor keys to the scene names used in log filenames.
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
  local spec factor scenario seed problem log_file status start_time end_time
  local -a problems=() scenarios=() seeds=()
  for spec in "${factors[@]}"; do
    IFS=: read -r factor scenario <<< "${spec}"
    for seed in 1 2 3; do
      problem="${instance_dir}/${factor}-distance785-seed=${seed}.npz"
      if [[ ! -f "${problem}" || ! -r "${problem}" ]]; then
        echo "Missing or unreadable distance problem: ${problem}" >&2
        return 1
      fi
      problems+=("${problem}")
      scenarios+=("${scenario}")
      seeds+=("${seed}")
    done
  done

  mkdir -p "${log_dir}"
  log_dir="$(cd "${log_dir}" && pwd)"
  cd "${root_dir}"
  activate_fastcheck_env "${conda_env}"

  local i
  local -a cmd
  for i in "${!problems[@]}"; do
    problem="${problems[i]}"
    scenario="${scenarios[i]}"
    seed="${seeds[i]}"
    log_file="${log_dir}/${scenario}-seed=${seed}-${log_suffix}.txt"
    cmd=("${PYTHON_BIN:-python}" -u "${entrypoint}" --problem "${problem}" "${solver_args[@]}")
    status=0
    (
      echo "======================================================================"
      echo "BEGIN ${round_label} ROUND 1/1 | scenario=${scenario} | seed=${seed} | $(date -Iseconds)"
      echo "CONFIG start=${start} solver=${solver} environment=${CONDA_DEFAULT_ENV:-unset} travel_time_mode=distance distance_km_per_slot=785.49"
      printf 'COMMAND:'
      printf ' %q' "${cmd[@]}"
      printf '\n'
      echo "----------------------------------------------------------------------"
      start_time="$(date +%s%N)"
      "${cmd[@]}" || status=$?
      end_time="$(date +%s%N)"
      awk -v start="${start_time}" -v end="${end_time}" \
        'BEGIN { printf "RUN_TOTAL_TIME_SEC: %.6f\n", (end - start) / 1000000000 }'
      echo "RUN_EXIT_STATUS: ${status}"
      echo "END ${round_label} ROUND 1/1 | scenario=${scenario} | seed=${seed} | status=${status} | $(date -Iseconds)"
      echo "======================================================================"
      exit "${status}"
    ) 2>&1 | tee -- "${log_file}" || status=$?
    if (( status != 0 )); then
      echo "${round_label} failed: ${scenario}, seed=${seed}; see ${log_file}" >&2
      return "${status}"
    fi
    echo "${round_label} complete: ${scenario}, seed=${seed} -> ${log_file}"
  done
}

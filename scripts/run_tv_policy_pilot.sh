#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-experiments/abilene_6h/policy_pilot/aligned}
mkdir -p "$out"
base=experiments/abilene_6h/instances/20040301-0000
for case in static-seed=1 joint_p0.1_a0.1-seed=1; do
    conda run --no-capture-output -n mpax_env python -u scripts/run_mpax_policy_reference.py \
        --problem "$base/$case.npz" --output "$out/$case-mpax.json" --checked-output 2>&1 | tee "$out/$case-mpax.log"
    conda run --no-capture-output -n pdpd python -u scripts/run_pdhg_policy_pilot.py \
        --problem "$base/$case.npz" --output "$out/$case-pdhg.csv" 2>&1 | tee "$out/$case-pdhg.log"
done

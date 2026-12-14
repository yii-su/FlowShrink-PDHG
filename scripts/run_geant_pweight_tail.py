"""Compare four warm-start pweight policies on one GEANT instance."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "TV-PDHG"))
from abilene_problem import load_problem
from rapdhg_warm_start_tv import TVMCNFWarmStartPDHG


POLICIES = {
    "baseline": (0.05, 1.25),
    "freeze": (0.0, 1.25),
    "smaller_step": (0.01, 1.25),
    "wider_band": (0.05, 2.0),
}
FIRST_POLICY_CHECK = 90001
LAST_WINDOW_START = 95001
MAX_ITER = 100000
CHECK_INTERVAL = 100
ETA, EPS_ABS, EPS_REL = 0.95, 1e-2, 1e-7


def summarize(name, rows, info):
    start, stop = FIRST_POLICY_CHECK, LAST_WINDOW_START
    regular = [r for r in rows if r["iteration"] % CHECK_INTERVAL == 1]
    first = [r for r in regular if start <= r["iteration"] < stop]
    last = [r for r in regular if r["iteration"] >= stop]
    tail = [r for r in rows if r["iteration"] >= start]
    result = {
        "policy": name, "iterations": info["iterations"], "converged": info["converged"],
        "solver_segment_s": info["solver_time_s"],
        "early_window_checks": len(first), "late_window_checks": len(last),
        "tail_weight_updates": sum(a["pweight"] != b["pweight"] for a, b in zip(tail, tail[1:])),
        "tail_weight_min": min((r["pweight"] for r in tail), default=None),
        "tail_weight_max": max((r["pweight"] for r in tail), default=None),
        "tail_extrapolation_resets": sum(r["extrapolation_reset"] for r in tail),
    }
    directions = np.sign(np.diff([r["pweight"] for r in tail]))
    directions = directions[directions != 0]
    result["tail_weight_reversals"] = int(np.count_nonzero(np.diff(directions)))
    for field in ("capacity_violation", "rp_rel", "rd_rel", "gap_rel", "rd_x_abs",
                  "control_ratio", "stop_ratio"):
        result[f"final_{field}"] = rows[-1][field]
        for label, window in (("early", first), ("late", last)):
            values = [row[field] for row in window]
            p10, p50, p90 = np.quantile(values, (0.1, 0.5, 0.9)) if values else (None,) * 3
            result[f"{label}_{field}_p10"] = p10
            result[f"{label}_{field}_median"] = p50
            result[f"{label}_{field}_p90"] = p90
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    problem = load_problem(args.problem)
    metadata = json.loads(str(problem["metadata_json"]))
    model = TVMCNFWarmStartPDHG(dtype=torch.float64, device="cuda:0")
    model.create_data_from_problem(problem)
    setup = {
        "problem": str(args.problem.resolve()), "metadata": metadata,
        "model": {"N": model.N, "M": model.M, "Q": model.Q, "H": model.H,
                  "x": model.I, "X": model.Q, "y": model.J},
        "gpu": torch.cuda.get_device_name(model.device), "torch": torch.__version__,
        "dtype": "float64", "torch_compile": True, "dynamic": True,
        "warm_init": "original", "warm_start_batches": model.warm_start_batches,
        "capacity_price_scale": model.capacity_price_scale, "eta": ETA,
        "eps_abs": EPS_ABS, "eps_rel": EPS_REL, "max_iter": MAX_ITER,
        "check_interval": CHECK_INTERVAL, "first_policy_check": FIRST_POLICY_CHECK,
        "snapshot_after": FIRST_POLICY_CHECK - CHECK_INTERVAL,
        "last_window_start": LAST_WINDOW_START, "repeats_per_policy": 1,
        "tail_policies": {name: {"log_step": step, "band": [1 / high, high]}
                          for name, (step, high) in POLICIES.items()},
    }
    (args.output / "config.json").write_text(json.dumps(setup, indent=2) + "\n")
    print("INSTANCE", setup["model"], "GPU", setup["gpu"], flush=True)
    model.pdhg_step_fn = torch.compile(model.pdhg_step_fn, dynamic=True)
    initials = model.make_initials()
    print("WARM START", model.warm_start_info, flush=True)
    summaries = []
    snapshot = None

    def save(state):
        nonlocal snapshot
        snapshot = state.to("cpu")
        print(f"FORK SNAPSHOT iter={state.iteration} weight={snapshot.pweight.item():.6g}", flush=True)

    for name, (step, upper) in POLICIES.items():
        baseline = name == "baseline"
        if not baseline and snapshot is None:
            print("Baseline converged before the policies could diverge.", flush=True)
            break
        print(f"RUN {name} step={step:g} band=[{1 / upper:g}, {upper:g}]", flush=True)
        rows = []
        model.weight_update_scaling = step
        with (args.output / f"{name}.csv").open("w", newline="", buffering=1) as file:
            writer = None

            def record(row):
                nonlocal writer
                row["stop_ratio"] = max(row[k] for k in ("rp_rel", "rd_rel", "gap_rel")) / EPS_REL
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row)
                if (row["iteration"] - 1) % 5000 == 0:
                    print(f"{name} iter={row['iteration']} pweight={row['pweight']:.6g} "
                          f"cap={row['capacity_violation']:.4g} "
                          f"stop_ratio={row['stop_ratio']:.4g}", flush=True)

            result = model.pdhg_solve(
                initials=initials if baseline else None,
                resume_state=None if baseline else snapshot,
                save_state_at=(setup["snapshot_after"], save) if baseline else None,
                pweight_ratio_upper=upper, weight_diagnostics=True, checkpoint_callback=record,
                max_iter=MAX_ITER, check_interval=CHECK_INTERVAL, eta=ETA, verbose=False,
                eps_abs=EPS_ABS, eps_rel=EPS_REL)
        info = result[-1]
        del result
        if baseline:
            del initials
        if not baseline:
            for field in ("pweight", "rp_rel", "rd_rel", "gap_rel", "control_ratio"):
                if not np.isclose(rows[0][field], fork_row[field], rtol=1e-7, atol=1e-12):
                    raise RuntimeError(f"{name} fork check differs for {field}")
        else:
            fork_row = next((r for r in rows if r["iteration"] == FIRST_POLICY_CHECK), None)
            if fork_row is None:
                snapshot = None
        summaries.append(summarize(name, rows, info))
        with (args.output / "summary.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=summaries[0].keys())
            writer.writeheader()
            writer.writerows(summaries)
        print(f"DONE {name} iter={info['iterations']} converged={info['converged']} "
              f"stop_ratio={rows[-1]['stop_ratio']:.6g}", flush=True)


if __name__ == "__main__":
    main()

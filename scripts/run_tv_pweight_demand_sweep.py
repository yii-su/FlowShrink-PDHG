"""Measure TV-PDHG weight adaptation after scaling only batch demand."""

import argparse
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import re
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "TV-PDHG"))
from abilene_problem import load_problem
from rapdhg_cold_start_tv import add_termination_arguments, validate_termination_arguments
from rapdhg_warm_start_tv import TVMCNFWarmStartPDHG


CHECKPOINT = re.compile(
    r"Iter\s+(\d+) \| r_p=(\S+) \| r_d=(\S+) \| cap=(\S+)"
    r" \| obj=(\S+) \| pweight=(\S+)"
)


def read_checkpoints(log):
    for line in log.splitlines():
        match = CHECKPOINT.fullmatch(line)
        if match:
            iteration, primal, dual, cap, objective, weight = match.groups()
            yield {
                "iteration": int(iteration), "primal": float(primal), "dual": float(dual),
                "capacity_violation": float(cap), "objective": float(objective),
                "pweight": float(weight),
            }


def weight_changes(checkpoints):
    weights = [row["pweight"] for row in checkpoints]
    directions = [(b > a) - (b < a) for a, b in zip(weights, weights[1:]) if a != b]
    reversals = sum(a != b for a, b in zip(directions, directions[1:]))
    return len(directions), reversals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    add_termination_arguments(parser)
    args = parser.parse_args()
    validate_termination_arguments(parser, args)
    scales = (0.1, 0.3, 0.5, 1.0)
    steps = (0.05, 0.1, 0.25)
    check_interval, eta = args.check_interval, 0.95
    tolerances = {"eps_abs": args.eps_abs, "eps_rel": args.eps_rel}
    base = load_problem(args.problem)
    metadata = json.loads(str(base["metadata_json"]))
    args.output.mkdir(parents=True, exist_ok=False)
    settings = {
        "problem": str(args.problem), "scale_target": "batch_demand",
        "factor": metadata["factor"], "seed": metadata["seed"], "demand_scales": scales,
        "pweight_log_steps": steps, "max_iter": args.max_iter, **tolerances,
        "check_interval": check_interval, "eta": eta,
        "dtype": "float64", "device": args.device,
        "gpu": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None,
        "torch": torch.__version__, "compiled": True, "warm_start_batches": 10,
        "capacity_price_scale": 2.0, "tail_max_checkpoints": 21,
    }
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(json.dumps(settings), flush=True)

    with (args.output / "summary.csv").open("w", newline="") as summary, \
            (args.output / "checkpoints.csv").open("w", newline="") as checkpoints:
        summary_writer = checkpoint_writer = None
        for scale in scales:
            problem = dict(base, batch_demand=scale * base["batch_demand"])
            solver = TVMCNFWarmStartPDHG(dtype=torch.float64, device=args.device)
            solver.create_data_from_problem(problem)
            initials = solver.make_initials()
            initial_load = solver._capacity(initials[0])
            initial_stats = {
                "total_demand": float(solver.d.sum()),
                "warm_delivered": float(initials[1].sum()),
                "warm_max_load_ratio": float((initial_load / solver.c).max()),
                "warm_overloaded_slots": int((initial_load > solver.c).sum()),
            }
            solver.pdhg_step_fn = torch.compile(solver.pdhg_step_fn, dynamic=True)
            solver.pdhg_solve(initials=initials, max_iter=2, verbose=False,
                              check_interval=check_interval, eta=eta, **tolerances)
            for step in steps:
                config = {"demand_scale": scale, "pweight_log_step": step}
                print("Running", config, flush=True)
                solver.weight_update_scaling = step
                log = io.StringIO()
                with redirect_stdout(log):
                    _, delivered, _, _, price, info = solver.pdhg_solve(
                        initials=initials, max_iter=args.max_iter,
                        check_interval=check_interval, eta=eta, verbose=True, **tolerances,
                    )
                trace = list(read_checkpoints(log.getvalue()))
                if not trace or trace[-1]["iteration"] != info["iterations"]:
                    raise RuntimeError("PDHG checkpoint log is incomplete")
                tail = trace[-settings["tail_max_checkpoints"]:]
                updates, reversals = weight_changes(tail)
                best_residual = min(max(row["primal"], row["dual"]) for row in trace)
                row = {
                    **config, **info, **initial_stats,
                    "delivered": float(delivered.sum()),
                    "slots_with_positive_price": int((price > 1e-6).sum()),
                    "best_max_residual_from_log": best_residual,
                    "tail_intervals": len(tail) - 1, "tail_weight_updates": updates,
                    "tail_weight_reversals": reversals,
                    "tail_pweight_min": min(row["pweight"] for row in tail),
                    "tail_pweight_max": max(row["pweight"] for row in tail),
                }
                if summary_writer is None:
                    summary_writer = csv.DictWriter(summary, fieldnames=list(row))
                    summary_writer.writeheader()
                    checkpoint_writer = csv.DictWriter(checkpoints, fieldnames=[*config, *trace[0]])
                    checkpoint_writer.writeheader()
                summary_writer.writerow(row)
                checkpoint_writer.writerows({**config, **item} for item in trace)
                summary.flush()
                checkpoints.flush()
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()

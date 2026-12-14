"""Run one cold and three warm TV-PDHG solves per topology; retain every check."""
import argparse
from contextlib import redirect_stdout
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "TV-PDHG"))

from abilene_problem import load_problem
from rapdhg_cold_start_tv import TVMCNFPDHG
from rapdhg_warm_start_tv import TVMCNFWarmStartPDHG, WARM_INIT_MODES

CASES = {
    "abilene": ("abilene_6h_distance785/instances/20040301-0000/"
                "joint_p0.5_a0.3-distance785-seed=1.npz", 30000),
    "geant": ("geant_18h/instances/20050504-1530/static-distance-seed=1.npz", 5000),
    "germany50": ("germany50_1h/instances/20050215-0000/static-distance-seed=1.npz", 5000),
}
METHODS = ("cold", *WARM_INIT_MODES)
SOLVE = {"tol": 0.01, "check_interval": 100, "eta": 0.95,
         "residual_mode": "abs", "overrelax_rho": 1.0}
INIT = {"batches": 10, "capacity_price_scale": 2.0, "pweight_log_step": 0.05}


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


@torch.no_grad()
def initial_metrics(s, initials):
    x, X, y, nu, lam = initials
    bal = s._balance(x, X, y)
    slack = s._capacity(x) - s.c
    violation = slack.clamp_min(0)
    # At iteration 0 there is no step-based dual residual. These are
    # projected stationarity norms evaluated at the actual initial point.
    gx = s.p + nu[s.x_dst_state] - nu[s.x_src_state] + s._capacity_transpose(lam)
    gX = 2 * s.W * (X - s.d) + nu[s.source_state]
    gy = -nu[s.y_state]
    sx = gx.minimum(x / s.tx0)
    sX = gX.maximum((X - s.d) / s.tX0).minimum(X / s.tX0)
    sy = gy.minimum(y / s.ty0)
    stats = {
        "flow_abs": torch.linalg.vector_norm(bal),
        "capacity_abs": torch.linalg.vector_norm(violation),
        "capacity_max": violation.max(),
        "overloaded_slots_gt_1e_8": (violation > 1e-8).sum(),
        "active_price_on_slack_l2": torch.linalg.vector_norm(lam.minimum((-slack).clamp_min(0))),
        "stationarity_x": torch.linalg.vector_norm(sx),
        "stationarity_X": torch.linalg.vector_norm(sX),
        "stationarity_y": torch.linalg.vector_norm(sy),
        "dispatch_fraction": X.sum() / s.d.sum(),
        "dispatch": X.sum(),
        "demand_sum": s.d.sum(),
        "demand_max": s.d.max(),
        "objective": s.objective(x, X),
    }
    for label, mask in zip(("p90_p99", "p99_plus"), s.large_demand_masks):
        stats[f"{label}_dispatch"] = X[mask].sum()
        stats[f"{label}_demand"] = s.d[mask].sum()
        stats[f"{label}_stationarity_X"] = torch.linalg.vector_norm(sX[mask])
    return dict(zip(stats, torch.stack(tuple(stats.values())).tolist()))


def run_case(name, args):
    relpath, default_budget = CASES[name]
    budget = args.max_iter if args.max_iter is not None else default_budget
    path = ROOT / "experiments" / relpath
    problem = load_problem(path)
    case_dir = args.out / name
    case_dir.mkdir()
    s = TVMCNFWarmStartPDHG(dtype=torch.float64, device=args.device, **INIT)
    N, M, Q, H, I, J = s.create_data_from_problem(problem)
    if not args.no_compile:
        s.pdhg_step_fn = torch.compile(s.pdhg_step_fn, dynamic=True)
    write_json(case_dir / "instance.json", {
        "problem": str(path.relative_to(ROOT)),
        "N": N, "M": M, "Q": Q, "H": H, "I": I, "J": J,
        "balance_rows": s._balance_buffer.numel(), "capacity_rows": s.c.numel(),
        "max_iter": budget, "demand_groups": s.demand_group_metadata(),
    })

    def synchronize():
        if s.device.type == "cuda":
            torch.cuda.synchronize(s.device)

    # Compile once per topology so compilation is excluded from all solve times.
    if not args.no_compile:
        with torch.no_grad():
            x, X, y, nu, lam = TVMCNFPDHG.make_initials(s)
            eta = s._tensor(SOLVE["eta"])
            rho = s._tensor(SOLVE["overrelax_rho"])
            s.pdhg_step_fn(x, X, y, nu, lam, x.clone(), X.clone(), y.clone(), eta, eta, rho)
            synchronize()
            del x, X, y, nu, lam

    rows = []
    for method in METHODS:
        print(f"{name} {method}: start ({budget} iterations max)", flush=True)
        with (case_dir / f"{method}.log").open("w", buffering=1) as log, \
                (case_dir / f"{method}.jsonl").open("w", buffering=1) as raw, \
                redirect_stdout(log):
            start = perf_counter()
            initials = TVMCNFPDHG.make_initials(s) if method == "cold" else s.make_initials(method)
            synchronize()
            init_s = perf_counter() - start
            init = initial_metrics(s, initials)
            if method != "cold":
                init.update(s.warm_start_info)
            init["initialization_time_s"] = init_s
            write_json(case_dir / f"{method}.initial.json", init)

            def record(row):
                raw.write(json.dumps(row, allow_nan=False) + "\n")

            solution = s.pdhg_solve(initials, max_iter=budget, verbose=True,
                                    checkpoint_callback=record, **SOLVE)
            info = solution[-1]
            actual_delivery = solution[2].sum().item()
            row = {
                "topology": name, "method": method, "max_iter": budget,
                "initialization_time_s": init_s,
                "initial_flow_abs": init["flow_abs"], "initial_capacity_abs": init["capacity_abs"],
                "initial_capacity_max": init["capacity_max"],
                "initial_stationarity_x": init["stationarity_x"],
                "initial_stationarity_X": init["stationarity_X"],
                "initial_dispatch_fraction": init["dispatch_fraction"],
                "final_dispatch_fraction": solution[1].sum().item() / init["demand_sum"],
                "final_delivery_fraction": actual_delivery / init["demand_sum"],
                **info,
            }
            del solution, initials
            write_json(case_dir / f"{method}.final.json", row)
        print(f"{name} {method}: {row['iterations']} it "
              f"rp={row['primal']:.4g} rd={row['dual']:.4g} "
              f"solve={row['solver_time_s']:.1f}s", flush=True)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--case", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument("--max-iter", type=int)
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not accessible")
    if device.type == "cpu":
        torch.set_num_threads(4)
    args.out.mkdir(parents=True)
    write_json(args.out / "settings.json", {
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "device": args.device, "dtype": "float64", "compiled": not args.no_compile,
        "compiler_warmup": "one PDHG step on zero initial iterates per topology",
        "methods": METHODS, "cases": args.case, "seed": 1,
        "initialization": INIT, "solver": SOLVE,
    })
    with (args.out / "summary.csv").open("w", newline="") as file:
        writer = None
        for case in args.case:
            rows = run_case(case, args)
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            file.flush()
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

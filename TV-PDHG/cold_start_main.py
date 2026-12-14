"""Build an Abilene TV-MCNF problem and run cold-start PDHG.

Examples:
    python TV-PDHG/cold_start_main.py --problem instance.npz --device cuda:0
    python TV-PDHG/cold_start_main.py --factor static --seed 1 --device cpu
    python TV-PDHG/cold_start_main.py --factor static --output instance.npz --build-only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from abilene_problem import build_problem, factor_matrix, load_problem
from rapdhg_cold_start_tv import TVMCNFPDHG


def parse_dtype(value: str) -> torch.dtype:
    aliases = {
        "32": torch.float32, "float": torch.float32, "float32": torch.float32,
        "fp32": torch.float32, "64": torch.float64, "double": torch.float64,
        "float64": torch.float64, "fp64": torch.float64,
    }
    dtype = aliases.get(value.lower().removeprefix("torch."))
    if dtype is None:
        raise argparse.ArgumentTypeError("dtype must be float32 or float64")
    return dtype


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--problem", type=Path, help="load an existing shared NPZ problem")
    parser.add_argument("--start", default="20040301-0000",
                        help="first of 72 five-minute matrices, YYYYMMDD-HHMM")
    parser.add_argument("--factor", choices=factor_matrix(), default="static")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--rho", type=float, default=0.8,
                        help="capacity scaling for problem construction")
    parser.add_argument("--lambda-weight", type=float, default=10.)
    parser.add_argument("--travel-time-mode", choices=("hop", "distance"), default="hop")
    parser.add_argument("--distance-km-per-slot", type=float)
    parser.add_argument("--deadline-slots", type=int)
    parser.add_argument("--demand-reference", type=float, help="normalizer in Mbit")
    parser.add_argument("--list-factors", action="store_true")
    parser.add_argument("--output", type=Path, help="save the constructed problem as NPZ")
    parser.add_argument("--build-only", action="store_true",
                        help="construct and save a problem without running PDHG")
    parser.add_argument("--dtype", type=parse_dtype, default=torch.float64)
    parser.add_argument("--device", type=torch.device,
                        default=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--max-iter", type=int, default=100000)
    parser.add_argument("--tol", type=float, default=1e-2)
    parser.add_argument("--check-interval", type=int, default=100)
    parser.add_argument("--eta", type=float, default=0.95)
    parser.add_argument("--verbose", action="store_true")
    residual_group = parser.add_mutually_exclusive_group()
    residual_group.add_argument("--abs-res", dest="residual_mode", action="store_const",
                                const="abs", help="use absolute residuals for convergence")
    residual_group.add_argument("--rel-res", dest="residual_mode", action="store_const",
                                const="rel", help="use relative residuals for convergence")
    parser.set_defaults(residual_mode="abs")
    parser.add_argument("--no-compile", dest="compile_step", action="store_false",
                        help="run the PDHG step without torch.compile")
    parser.set_defaults(compile_step=True)
    args = parser.parse_args(argv)
    if args.problem is not None and args.output is not None:
        parser.error("--problem and --output cannot be used together")
    if args.build_only and (args.problem is not None or args.output is None):
        parser.error("--build-only requires --output and cannot use --problem")
    if args.max_iter < 1 or args.check_interval < 1 or args.tol <= 0 or args.eta <= 0:
        parser.error("--max-iter, --check-interval, --tol and --eta must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.list_factors:
        print(json.dumps(factor_matrix(), indent=2))
        return
    started = perf_counter()
    if args.problem is None:
        data = build_problem(
            start=args.start, factor=args.factor, seed=args.seed,
            lambda_weight=args.lambda_weight, rho=args.rho,
            travel_time_mode=args.travel_time_mode,
            distance_km_per_slot=args.distance_km_per_slot,
            deadline_slots=args.deadline_slots,
            demand_reference=args.demand_reference)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.output, **data)
    else:
        data = load_problem(args.problem)
    metadata = json.loads(str(data["metadata_json"]))
    if args.build_only:
        print(json.dumps(metadata, indent=2))
        return

    solver = TVMCNFPDHG(dtype=args.dtype, device=args.device)
    solver.create_data_from_problem(data)
    print(f"Problem={args.problem or args.output or '<generated>'} "
          f"factor={metadata.get('factor')} seed={metadata.get('seed')} "
          f"N={data['num_nodes']} M={len(data['edge_src'])} "
          f"Q={len(data['batch_demand'])} H={data['horizon']} "
          f"dtype={args.dtype} device={args.device} residual_mode={args.residual_mode} "
          f"compiled={args.compile_step} "
          f"pweight_balance=normalized pweight_log_step={solver.weight_update_scaling}")
    if args.compile_step:
        solver.pdhg_step_fn = torch.compile(solver.pdhg_step_fn, dynamic=True)
    x, X, y, _, _, info = solver.pdhg_solve(
        max_iter=args.max_iter, tol=args.tol, check_interval=args.check_interval,
        eta=args.eta, verbose=args.verbose, residual_mode=args.residual_mode)
    delivered = X.sum().item()
    total = solver.d.sum().item()
    print(f"objective={info['objective']:.12g} delivered={delivered:.8g}/{total:.8g} "
          f"delivery_rate={delivered/max(total, 1e-30):.6f} "
          f"iterations={info['iterations']} converged={info['converged']} "
          f"primal_residual={info['primal']:.3e} dual_residual={info['dual']:.3e}")
    print(f"solver_time_s={info['solver_time_s']:.6f} "
          f"end_to_end_time_s={perf_counter()-started:.6f}")


if __name__ == "__main__":
    main()

"""Run MPAX on a shared TV-MCNF problem NPZ.

Run this entry point in the ``mpax_env`` conda environment, since its JAX and
CUDA stack is separate from the MOSEK/PDHG ``pdpd`` environment::

    conda run -n mpax_env python TV-MPAX/main.py --problem instance.npz
"""
from __future__ import annotations

import argparse
import json
import os
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

from tv_mcnf_mpax_solver import DEFAULT_EPS_ABS, DEFAULT_EPS_REL, TVMCNFMPAXSolver


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--problem", type=Path, required=True,
                        help="shared TV-MCNF NPZ produced by TV-PDHG/abilene_problem.py")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu",
                        help="JAX backend; GPU is the default for MPAX")
    parser.add_argument("--eps-abs", type=float, default=DEFAULT_EPS_ABS,
                        help="absolute part of the MPAX mixed tolerance")
    parser.add_argument("--eps-rel", type=float, default=DEFAULT_EPS_REL,
                        help="relative part of the MPAX mixed tolerance")
    parser.add_argument("--iteration-limit", "--max-iter", type=int, default=2_147_483_647)
    parser.add_argument("--check-tol", type=float, default=1e-2,
                        help=argparse.SUPPRESS)
    parser.add_argument("--verbose", action="store_true", help="show MPAX iteration log")
    parser.add_argument("--no-jit", dest="jit", action="store_false",
                        help="disable MPAX JIT compilation")
    parser.set_defaults(jit=True)
    args = parser.parse_args(argv)
    if not all(isfinite(v) and v > 0 for v in (args.eps_abs, args.eps_rel)) or args.iteration_limit <= 0:
        parser.error("solver tolerances and --iteration-limit must be positive")
    if args.check_tol <= 0:
        parser.error("--check-tol must be positive")
    return args


def load_problem(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def main(argv=None):
    args = parse_args(argv)
    if not args.problem.is_file():
        raise SystemExit(f"problem file does not exist: {args.problem}")
    started = perf_counter()
    data = load_problem(args.problem)

    # Configure the backend before any JAX device is initialized. A requested
    # GPU run fails clearly rather than silently falling back to the CPU.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platform_name", args.device)
    try:
        devices = jax.devices(args.device)
    except RuntimeError as exc:
        raise SystemExit(f"JAX {args.device} backend is unavailable: {exc}") from exc
    print(f"JAX backend={args.device} devices={devices}", flush=True)
    print(f"MPAX settings: jit={args.jit} warm_start=False eps_abs={args.eps_abs:g} "
          f"eps_rel={args.eps_rel:g} iteration_limit={args.iteration_limit}", flush=True)

    metadata = {}
    if "metadata_json" in data:
        metadata = json.loads(str(data["metadata_json"]))
    print(f"Problem={args.problem} protocol={metadata.get('protocol')} "
          f"N={int(data['num_nodes'])} M={len(data['edge_src'])} "
          f"Q={len(data['batch_demand'])} H={int(data['horizon'])} "
          f"seed={metadata.get('seed')}", flush=True)

    solver = TVMCNFMPAXSolver(
        eps_abs=args.eps_abs, eps_rel=args.eps_rel,
        iteration_limit=args.iteration_limit, verbose=args.verbose, jit=args.jit)
    result = solver.solve(data)
    check = solver.metrics(data, result)
    delivered = float(np.sum(result["X"]))
    total_demand = float(np.sum(data["batch_demand"]))
    mpax_result = result["solver_result"]
    from mpax.utils import TerminationStatus
    status_code = int(mpax_result.termination_status)
    try:
        status = TerminationStatus(status_code).name
    except ValueError:
        status = str(status_code)
    print(f"MPAX status={status} iterations={mpax_result.iteration_count} "
          f"solver_time_s={result['runtime']:.6f} "
          f"primal_residual={mpax_result.primal_residual_norm:.3e} "
          f"dual_residual={mpax_result.dual_residual_norm:.3e} "
          f"relative_primal_residual={mpax_result.relative_primal_residual_norm:.3e} "
          f"relative_dual_residual={mpax_result.relative_dual_residual_norm:.3e} "
          f"absolute_gap={mpax_result.absolute_optimality_gap:.3e} "
          f"relative_gap={mpax_result.relative_optimality_gap:.3e}")
    print(f"objective={check['objective']:.12g} delivered={delivered:.8g}/"
          f"{total_demand:.8g} delivery_rate={delivered/max(total_demand, 1e-30):.6f}")
    print("Feasibility: " + " ".join(
        f"{key}={check[key]:.3e}" for key in
        ("balance_max", "capacity_violation_max", "delivery_identity_max",
         "bounds_violation_max")))
    passed = status == "OPTIMAL"
    print(f"Correctness check: {'PASS' if passed else 'FAIL'}")
    print(f"end_to_end_time_s={perf_counter() - started:.6f}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

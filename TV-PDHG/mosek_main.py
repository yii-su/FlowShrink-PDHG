"""MOSEK reference for a shared Section 6.2 TV-MCNF problem NPZ."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
_problem_spec = importlib.util.spec_from_file_location(
    "abilene_problem", ROOT / "TV-PDHG" / "abilene_problem.py"
)
_problem = importlib.util.module_from_spec(_problem_spec)
assert _problem_spec.loader is not None
_problem_spec.loader.exec_module(_problem)
_reference_spec = importlib.util.spec_from_file_location(
    "tv_mcnf_mpax_solver", ROOT / "TV-MPAX" / "tv_mcnf_mpax_solver.py"
)
_reference = importlib.util.module_from_spec(_reference_spec)
assert _reference_spec.loader is not None
_reference_spec.loader.exec_module(_reference)
TVMCNFMPAXSolver = _reference.TVMCNFMPAXSolver


def solve_mosek(data: dict, *, verbose: bool = False) -> dict:
    """Solve the QP in TV-MCNF-formulation.md and return PDHG-compatible arrays."""
    try:
        import mosek
    except ImportError as exc:
        raise RuntimeError("MOSEK Python package is unavailable in this environment") from exc

    x_keys, y_keys = TVMCNFMPAXSolver.variable_indices(data)
    q_count = len(data["batch_demand"])
    x_count, y_count = len(x_keys), len(y_keys)
    x_start, X_start, y_start = 0, x_count, x_count + q_count
    variable_count = x_count + q_count + y_count

    # Sparse equality rows for Bx + SX - Dy = 0, indexed by (batch,time,node).
    states = {}
    for row, (e, q, t) in enumerate(x_keys):
        tau = int(data["travel_time"][e, data["batch_commodity"][q]])
        src_state = (q, t, int(data["edge_src"][e]))
        dst_state = (q, t + tau, int(data["edge_dst"][e]))
        states.setdefault(src_state, len(states))
        states.setdefault(dst_state, len(states))
    for q in range(q_count):
        key = (q, int(data["release_time"][q]), int(data["batch_src"][q]))
        states.setdefault(key, len(states))
    for q, t in y_keys:
        key = (q, t, int(data["batch_dst"][q]))
        states.setdefault(key, len(states))

    equality_count = len(states)
    capacity_count = len(data["edge_src"]) * data["horizon"]
    constraint_count = equality_count + capacity_count
    row_idx: list[int] = []
    col_idx: list[int] = []
    coefficients: list[float] = []

    for i, (e, q, t) in enumerate(x_keys):
        tau = int(data["travel_time"][e, data["batch_commodity"][q]])
        row_idx.extend((states[q, t, int(data["edge_src"][e])],
                        states[q, t + tau, int(data["edge_dst"][e])]))
        col_idx.extend((x_start + i, x_start + i))
        coefficients.extend((-1.0, 1.0))
    for q in range(q_count):
        key = (q, int(data["release_time"][q]), int(data["batch_src"][q]))
        row_idx.append(states[key])
        col_idx.append(X_start + q)
        coefficients.append(1.0)
    for j, (q, t) in enumerate(y_keys):
        key = (q, t, int(data["batch_dst"][q]))
        row_idx.append(states[key])
        col_idx.append(y_start + j)
        coefficients.append(-1.0)

    for i, (e, q, t) in enumerate(x_keys):
        tau = int(data["travel_time"][e, data["batch_commodity"][q]])
        for theta in range(t, t + tau):
            row_idx.append(equality_count + theta * len(data["edge_src"]) + e)
            col_idx.append(x_start + i)
            coefficients.append(1.0)

    # Expand sum_q w_q (X_q-d_q)^2 + p'x into 1/2 z'Qz + c'z.
    q_sub_i = [X_start + q for q in range(q_count)]
    q_sub_j = list(q_sub_i)
    q_values = (2.0 * np.asarray(data["unmet_weight"], dtype=np.float64)).tolist()
    c = np.zeros(variable_count, dtype=np.float64)
    edge_cost = np.asarray(data["edge_cost"], dtype=np.float64)
    for i, (e, _q, t) in enumerate(x_keys):
        c[x_start + i] = float(edge_cost[e] if edge_cost.ndim == 1
                                else edge_cost[e, t])
    c[X_start:X_start + q_count] = (
        -2.0 * np.asarray(data["unmet_weight"]) * np.asarray(data["batch_demand"])
    )

    lower = np.zeros(variable_count, dtype=np.float64)
    upper = np.full(variable_count, np.inf, dtype=np.float64)
    upper[X_start:X_start + q_count] = data["batch_demand"]
    row_lower = np.zeros(constraint_count, dtype=np.float64)
    row_upper = np.zeros(constraint_count, dtype=np.float64)
    row_lower[equality_count:] = -np.inf
    row_upper[equality_count:] = np.asarray(data["edge_capacity"], dtype=np.float64).T.reshape(-1)

    try:
        with mosek.Env() as env:
            with env.Task(0, 0) as task:
                task.putintparam(mosek.iparam.log, 3 if verbose else 0)
                if verbose:
                    task.set_Stream(mosek.streamtype.log,
                                    lambda message: print(message, end="", flush=True))
                task.appendvars(variable_count)
                task.appendcons(constraint_count)
                var_ids = np.arange(variable_count, dtype=np.int32)
                var_keys = np.full(variable_count, mosek.boundkey.lo, dtype=np.int32)
                var_keys[X_start:X_start + q_count] = mosek.boundkey.ra
                task.putvarboundlist(var_ids, var_keys, lower, upper)
                con_ids = np.arange(constraint_count, dtype=np.int32)
                con_keys = np.full(constraint_count, mosek.boundkey.fx, dtype=np.int32)
                con_keys[equality_count:] = mosek.boundkey.up
                task.putconboundlist(con_ids, con_keys, row_lower, row_upper)
                task.putaijlist(np.asarray(row_idx, dtype=np.int32),
                                np.asarray(col_idx, dtype=np.int32),
                                np.asarray(coefficients, dtype=np.float64))
                task.putclist(var_ids, c)
                task.putqobj(np.asarray(q_sub_i, dtype=np.int32),
                             np.asarray(q_sub_j, dtype=np.int32),
                             np.asarray(q_values, dtype=np.float64))
                task.putobjsense(mosek.objsense.minimize)
                task.optimize()
                status = task.getsolsta(mosek.soltype.itr)
                if status != mosek.solsta.optimal:
                    raise RuntimeError(f"MOSEK did not return an optimal solution: {status}")
                solution = np.asarray(task.getxx(mosek.soltype.itr), dtype=np.float64)
                runtime = float(task.getdouinf(mosek.dinfitem.optimizer_time))
    except mosek.Error as exc:
        raise RuntimeError(f"MOSEK failed to solve the TV-MCNF-QP: {exc}") from exc

    return {
        "objective": _objective(data, x_keys, solution[:x_count],
                                solution[X_start:X_start + q_count]),
        "x": solution[:x_count],
        "X": solution[X_start:X_start + q_count],
        "y": solution[y_start:],
        "x_keys": x_keys,
        "y_keys": y_keys,
        "runtime": runtime,
        "status": str(status),
    }


def _objective(data: dict, x_keys: list[tuple[int, int, int]], x: np.ndarray,
               X: np.ndarray) -> float:
    costs = np.asarray(data["edge_cost"])
    edge_cost = np.asarray([costs[e] if costs.ndim == 1 else costs[e, t]
                            for e, _, t in x_keys])
    return float(np.dot(data["unmet_weight"], (X - data["batch_demand"]) ** 2)
                 + np.dot(edge_cost, x))


def solve_pdhg(data: dict, max_iter: int, eps_abs: float, eps_rel: float, device: str) -> dict:
    import torch
    from rapdhg_cold_start_tv import TVMCNFPDHG

    solver = TVMCNFPDHG(dtype=torch.float64, device=device)
    solver.create_data_from_problem(data)
    x, X, y, _, _, info = solver.pdhg_solve(
        max_iter=max_iter, eps_abs=eps_abs, eps_rel=eps_rel, verbose=False)
    return {
        "objective": info["objective"],
        "x": x.cpu().numpy(),
        "X": X.cpu().numpy(),
        "y": y.cpu().numpy(),
        "x_keys": list(zip(solver.x_e.tolist(), solver.x_q.tolist(), solver.x_t.tolist())),
        "y_keys": list(zip(solver.y_q.tolist(), solver.y_t.tolist())),
        "info": info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("mosek", "pdhg", "both"), default="mosek")
    parser.add_argument("--problem", type=Path, required=True,
                        help="problem NPZ produced by abilene_problem.py")
    parser.add_argument("--iteration-limit", "--max-iter", dest="max_iter",
                        type=int, default=20000)
    parser.add_argument("--eps-abs", type=float, default=1e-2, help="PDHG absolute tolerance")
    parser.add_argument("--eps-rel", type=float, default=1e-7, help="PDHG relative tolerance")
    parser.add_argument("--check-tol", type=float, default=1e-5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--verbose", action="store_true", help="show MOSEK log")
    args = parser.parse_args()
    if args.check_tol <= 0:
        parser.error("--check-tol must be positive")

    started = perf_counter()
    data = _problem.load_problem(args.problem)
    metadata = json.loads(str(data["metadata_json"]))
    print(f"Problem={args.problem} protocol={metadata.get('protocol')} "
          f"N={data['num_nodes']} M={len(data['edge_src'])} Q={len(data['batch_demand'])} "
          f"H={data['horizon']} seed={metadata.get('seed')}")

    results = {}
    if args.solver in ("mosek", "both"):
        try:
            run_started = perf_counter()
            results["MOSEK"] = solve_mosek(data, verbose=args.verbose)
            results["MOSEK"]["wall_time"] = perf_counter() - run_started
        except RuntimeError as exc:
            parser.exit(2, f"{exc}\n")
    if args.solver in ("pdhg", "both"):
        run_started = perf_counter()
        results["PDHG"] = solve_pdhg(data, args.max_iter, args.eps_abs, args.eps_rel, args.device)
        results["PDHG"]["wall_time"] = perf_counter() - run_started

    for name, result in results.items():
        check = TVMCNFMPAXSolver.metrics(data, result)
        print(f"{name}: objective={check['objective']:.10g} "
              f"balance_max={check['balance_max']:.3e} "
              f"capacity_violation_max={check['capacity_violation_max']:.3e} "
              f"delivery_identity_max={check['delivery_identity_max']:.3e} "
              f"bounds_violation_max={check['bounds_violation_max']:.3e}")
        if name == "MOSEK":
            print(f"MOSEK status={result['status']} solver_time_s={result['runtime']:.3f} "
                  f"wall_time_s={result['wall_time']:.3f}")
        if name == "PDHG":
            print(f"PDHG iterations={result['info']['iterations']} "
                  f"converged={result['info']['converged']} "
                  f"wall_time_s={result['wall_time']:.3f}")
        errors = (check["balance_max"],
                  check["capacity_violation_max"], check["delivery_identity_max"],
                  check["bounds_violation_max"])
        passed = all(error <= args.check_tol for error in errors)
        print(f"{name} check: {'PASS' if passed else 'FAIL'} "
              f"(tolerance={args.check_tol:g})")
        if not passed:
            raise SystemExit(1)

    if "MOSEK" in results and "PDHG" in results:
        mosek_result, pdhg_result = results["MOSEK"], results["PDHG"]
        objective_error = abs(mosek_result["objective"] - pdhg_result["objective"])
        flow_error = float(np.max(np.abs(mosek_result["X"] - pdhg_result["X"])))
        print(f"PDHG vs MOSEK: objective_abs_error={objective_error:.3e} "
              f"X_error_max={flow_error:.3e}")
    print(f"end_to_end_time_s={perf_counter() - started:.3f}")


if __name__ == "__main__":
    main()

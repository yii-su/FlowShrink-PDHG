"""Section 6.1 Abilene TV-MCNF-QP correctness experiment.

The default run needs no Gurobi license.  Use ``--solver both`` after renewing
the license to compare Gurobi and PDHG on exactly the same generated instance.
All demand values are rates scaled by ``--demand-scale``; generated capacities
use the same scaled units.  Costs and capacities are sampled once per directed
edge and held constant over the three time slots.
"""
from __future__ import annotations

import argparse
import importlib.util
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ABILENE = ROOT / "time_varying_data" / "abilene"
TOPOLOGY = ABILENE / "sndlib-abilene.txt"
MATRICES = ABILENE / "directed-abilene-zhang-5min-over-6months-ALL-native"
DEMAND_ROW = re.compile(
    r"^\s*\S+\s*\(\s*(\S+)\s+(\S+)\s*\)\s+\S+\s+"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s+"
)


def read_demands(path: Path) -> dict[tuple[str, str], float]:
    """Read the DEMANDS section of one native SNDlib traffic matrix."""
    demands = {}
    inside = False
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped == "DEMANDS (":
                inside = True
                continue
            if inside and stripped == ")":
                break
            if not inside or not stripped or stripped.startswith("#"):
                continue
            match = DEMAND_ROW.match(line)
            if match is None:
                raise ValueError(f"Invalid DEMANDS row in {path}: {stripped}")
            src, dst, amount = match.groups()
            key = (src, dst)
            if key in demands:
                raise ValueError(f"Duplicate OD {key} in {path}")
            value = float(amount)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid demand for {key} in {path}")
            demands[key] = value
    if not demands:
        raise ValueError(f"No demands found in {path}")
    return demands


def build_instance(seed: int = 1, demand_scale: float = 0.01,
                   max_od_pairs: int | None = None) -> dict:
    """Use the first two 5-minute matrices as release times 0 and 1."""
    if not np.isfinite(demand_scale) or demand_scale <= 0:
        raise ValueError("demand_scale must be positive and finite")
    if max_od_pairs is not None and max_od_pairs <= 0:
        raise ValueError("max_od_pairs must be positive")
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from FlowShrink.sndlib_topology import read_sndlib_topology

    topology = read_sndlib_topology(TOPOLOGY)
    names = topology.node_ids
    node_index = {name: i for i, name in enumerate(names)}
    # SNDlib LINKS are undirected physical links; the MCNF graph has two arcs.
    directed_edges = sorted({(node_index[u], node_index[v])
                             for _, a, b in topology.links
                             for u, v in ((a, b), (b, a))})
    edge_src, edge_dst = np.asarray(directed_edges, dtype=np.int64).T
    matrix_paths = sorted(MATRICES.glob("demandMatrix-abilene-zhang-5min-*.txt"))[:2]
    if len(matrix_paths) != 2:
        raise FileNotFoundError("Expected the first two Abilene demand matrices")
    matrices = [read_demands(path) for path in matrix_paths]
    selected = sorted({pair for matrix in matrices for pair, value in matrix.items()
                       if value > 0 and pair[0] != pair[1]})
    if max_od_pairs is not None:
        # A small run still samples from both matrices and prioritizes directly
        # reachable OD pairs, which can have a nonzero optimal delivery.
        adjacent = {(names[u], names[v]) for u, v in directed_edges}
        selected.sort(key=lambda pair: (pair not in adjacent, pair))
        selected = selected[:max_od_pairs]
    batch_rows = [(node_index[s], node_index[d], value * demand_scale, r, (s, d))
                  for r, matrix in enumerate(matrices)
                  for s, d in selected
                  if (value := matrix.get((s, d), 0.0)) > 0]
    if not batch_rows:
        raise ValueError("Selected OD pairs have no positive demand")
    batch_src = np.asarray([row[0] for row in batch_rows], dtype=np.int64)
    batch_dst = np.asarray([row[1] for row in batch_rows], dtype=np.int64)
    demand = np.asarray([row[2] for row in batch_rows], dtype=np.float64)
    release = np.asarray([row[3] for row in batch_rows], dtype=np.int64)
    rng = np.random.default_rng(seed)
    # The capacity varies by edge but is fixed across all three slots.  The
    # direct OD demand is used only to set a useful scale for binding capacities.
    edge_cap = []
    for u, v in directed_edges:
        pair = (names[u], names[v])
        peak = max(matrix.get(pair, 0.0) for matrix in matrices) * demand_scale
        edge_cap.append(max(0.05, peak) * rng.uniform(0.55, 0.90))
    edge_cap = np.asarray(edge_cap, dtype=np.float64)
    edge_cost = rng.uniform(0.02, 0.10, len(directed_edges))
    return {
        "num_nodes": len(names), "node_ids": names,
        "edge_src": edge_src, "edge_dst": edge_dst,
        "edge_cost": edge_cost, "edge_capacity": np.repeat(edge_cap[:, None], 3, axis=1),
        "travel_time": np.ones((len(directed_edges), 1), dtype=np.int64),
        "batch_src": batch_src, "batch_dst": batch_dst,
        "batch_demand": demand, "batch_commodity": np.zeros(len(demand), dtype=np.int64),
        "release_time": release, "deadline": release + 1,
        "unmet_weight": np.ones(len(demand), dtype=np.float64),
        "horizon": 3, "matrix_paths": tuple(str(path) for path in matrix_paths),
        "batch_od": tuple(row[4] for row in batch_rows),
        "seed": seed, "demand_scale": demand_scale,
    }


def variable_indices(data: dict) -> tuple[list[tuple[int, int, int]], list[tuple[int, int]]]:
    """Feasible departure and delivery indices, independently of PDHG."""
    m = len(data["edge_src"])
    x_keys = [(e, q, t)
              for q in range(len(data["batch_demand"]))
              for t in range(int(data["release_time"][q]), int(data["deadline"][q]) + 1)
              for e in range(m)
              if t + int(data["travel_time"][e, data["batch_commodity"][q]])
              <= min(int(data["deadline"][q]), data["horizon"])]
    y_keys = [(q, t) for q in range(len(data["batch_demand"]))
              for t in range(int(data["release_time"][q]), int(data["deadline"][q]) + 1)]
    return x_keys, y_keys


def solve_gurobi(data: dict, *, verbose: bool = False) -> dict:
    """Solve the exact TV-MCNF-QP in TV-MCNF-formulation.md with gurobipy."""
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as exc:
        raise RuntimeError("gurobipy is unavailable") from exc
    try:
        model = gp.Model("Abilene_TV_MCNF_QP")
        model.Params.OutputFlag = int(verbose)
        model.Params.OptimalityTol = 1e-9
        model.Params.FeasibilityTol = 1e-9
        model.Params.BarConvTol = 1e-10
        x_keys, y_keys = variable_indices(data)
        x = model.addVars(x_keys, lb=0.0, name="x")
        y = model.addVars(y_keys, lb=0.0, name="y")
        q_count = len(data["batch_demand"])
        X = model.addVars(range(q_count), lb=0.0,
                          ub={q: float(data["batch_demand"][q]) for q in range(q_count)},
                          name="X")
        # Build sparse time-state incidence from each transport arc and sink.
        state_terms = defaultdict(list)
        cap_terms = defaultdict(list)
        for e, q, t in x_keys:
            tau = int(data["travel_time"][e, data["batch_commodity"][q]])
            state_terms[q, t, int(data["edge_src"][e])].append(-x[e, q, t])
            state_terms[q, t + tau, int(data["edge_dst"][e])].append(x[e, q, t])
            for theta in range(t, t + tau):
                cap_terms[e, theta].append(x[e, q, t])
        for q in range(q_count):
            state_terms[q, int(data["release_time"][q]), int(data["batch_src"][q])].append(X[q])
        for q, t in y_keys:
            state_terms[q, t, int(data["batch_dst"][q])].append(-y[q, t])
        # Zero rows are tautologies and need no explicit constraint.
        for (q, t, v), terms in state_terms.items():
            model.addConstr(gp.quicksum(terms) == 0, name=f"balance[{q},{t},{v}]")
        for e in range(len(data["edge_src"])):
            for theta in range(data["horizon"]):
                model.addConstr(gp.quicksum(cap_terms[e, theta])
                                <= float(data["edge_capacity"][e, theta]),
                                name=f"capacity[{e},{theta}]")
        obj = gp.quicksum(float(data["unmet_weight"][q])
                          * (X[q] - float(data["batch_demand"][q]))
                          * (X[q] - float(data["batch_demand"][q]))
                          for q in range(q_count))
        costs = np.asarray(data["edge_cost"])
        obj += gp.quicksum(float(costs[e] if costs.ndim == 1 else costs[e, t]) * x[e, q, t]
                           for e, q, t in x_keys)
        model.setObjective(obj, GRB.MINIMIZE)
        model.optimize()
        if model.Status != GRB.OPTIMAL:
            raise RuntimeError(f"Gurobi stopped with status {model.Status}")
        return {"objective": float(model.ObjVal),
                "x": np.asarray([x[key].X for key in x_keys]),
                "X": np.asarray([X[q].X for q in range(q_count)]),
                "y": np.asarray([y[key].X for key in y_keys]),
                "x_keys": x_keys, "y_keys": y_keys,
                "runtime": float(model.Runtime)}
    except gp.GurobiError as exc:
        raise RuntimeError(f"Gurobi could not start or solve (check license): {exc}") from exc


def analytical_reference(data: dict) -> dict:
    """Exact optimum for section 6.1's tau=1, deadline=release+1 case.

    A batch can only traverse a single physical arc.  Each directed arc and
    release slot has at most one batch, so each feasible delivery solves a
    scalar convex QP with its own arc capacity.
    """
    x_keys, y_keys = variable_indices(data)
    if not (np.all(data["travel_time"] == 1)
            and np.all(data["deadline"] == data["release_time"] + 1)):
        raise ValueError("Analytical reference requires tau=1 and deadline=release+1")
    arc = {(int(u), int(v)): e for e, (u, v) in
           enumerate(zip(data["edge_src"], data["edge_dst"]))}
    X = np.zeros(len(data["batch_demand"]))
    values = {}
    for q, (src, dst, d, r, w) in enumerate(zip(
            data["batch_src"], data["batch_dst"], data["batch_demand"],
            data["release_time"], data["unmet_weight"])):
        e = arc.get((int(src), int(dst)))
        if e is None:
            continue
        X[q] = np.clip(d - data["edge_cost"][e] / (2 * w),
                       0, data["edge_capacity"][e, r])
        values[e, q, int(r)] = X[q]
    x = np.asarray([values.get(key, 0.0) for key in x_keys])
    y = np.asarray([X[q] if t == data["release_time"][q] + 1 else 0.0
                    for q, t in y_keys])
    return {"objective": float(np.sum(data["unmet_weight"] * (X - data["batch_demand"])**2)
                               + np.dot(x, [data["edge_cost"][e] for e, _, _ in x_keys])),
            "x": x, "X": X, "y": y, "x_keys": x_keys, "y_keys": y_keys}


def metrics(data: dict, result: dict) -> dict:
    """Independently recompute objective, conservation and capacity errors."""
    x, X, y = result["x"], result["X"], result["y"]
    x_keys, y_keys = result["x_keys"], result["y_keys"]
    q_count, n, h = len(X), data["num_nodes"], data["horizon"]
    balance = np.zeros((q_count, h + 1, n))
    occupancy = np.zeros((len(data["edge_src"]), h))
    for value, (e, q, t) in zip(x, x_keys):
        tau = int(data["travel_time"][e, data["batch_commodity"][q]])
        balance[q, t, data["edge_src"][e]] -= value
        balance[q, t + tau, data["edge_dst"][e]] += value
        occupancy[e, t:t + tau] += value
    for q in range(q_count):
        balance[q, data["release_time"][q], data["batch_src"][q]] += X[q]
    delivered = np.zeros(q_count)
    for value, (q, t) in zip(y, y_keys):
        balance[q, t, data["batch_dst"][q]] -= value
        delivered[q] += value
    return {
        "objective": float(np.sum(data["unmet_weight"] * (X - data["batch_demand"])**2)
                           + np.dot(x, _costs_for_keys(data, x_keys))),
        "balance_max": float(np.max(np.abs(balance))),
        "capacity_violation_max": float(np.maximum(occupancy - data["edge_capacity"], 0).max()),
        "delivery_identity_max": float(np.max(np.abs(delivered - X))),
        "bounds_violation_max": float(max(np.maximum(-x, 0).max(), np.maximum(-y, 0).max(),
                                          np.maximum(-X, 0).max(),
                                          np.maximum(X - data["batch_demand"], 0).max())),
    }


def solve_pdhg(data: dict, max_iter: int, tol: float, device: str) -> dict:
    import torch
    spec = importlib.util.spec_from_file_location("rapdhg_cold_start_tv",
                                                   Path(__file__).with_name("rapdhg_cold_start_tv.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    solver = module.TVMCNFPDHG(dtype=torch.float64, device=device)
    keys = ("num_nodes", "edge_src", "edge_dst", "edge_cost", "edge_capacity",
            "travel_time", "batch_src", "batch_dst", "batch_demand",
            "batch_commodity", "release_time", "deadline", "unmet_weight", "horizon")
    solver.create_data_from_arrays(**{key: data[key] for key in keys if key != "edge_cost"},
                                   edge_cost=np.asarray(data["edge_cost"])[:, 0]
                                   if np.asarray(data["edge_cost"]).ndim == 2
                                   else data["edge_cost"],
                                   edge_cost_time=(data["edge_cost"] if np.asarray(
                                       data["edge_cost"]).ndim == 2 else None))
    expected_x, expected_y = variable_indices(data)
    actual_x = list(zip(solver.x_e.cpu().tolist(), solver.x_q.cpu().tolist(),
                        solver.x_t.cpu().tolist()))
    actual_y = list(zip(solver.y_q.cpu().tolist(), solver.y_t.cpu().tolist()))
    if actual_x != expected_x or actual_y != expected_y:
        raise AssertionError("PDHG variable ordering differs from the reference model")
    x, X, y, _, _, info = solver.pdhg_solve(max_iter=max_iter, tol=tol,
                                             check_interval=100, verbose=False)
    return {"objective": float(solver.objective(x, X)),
            "x": x.cpu().numpy(), "X": X.cpu().numpy(), "y": y.cpu().numpy(),
            "x_keys": expected_x, "y_keys": expected_y, "info": info}


def _costs_for_keys(data: dict, keys):
    costs = np.asarray(data["edge_cost"])
    return np.asarray([costs[e] if costs.ndim == 1 else costs[e, t]
                       for e, _, t in keys])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("pdhg", "gurobi", "both"), default="pdhg")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--demand-scale", type=float, default=0.01)
    parser.add_argument("--max-od-pairs", type=int, help="optional small prefix of OD pairs")
    parser.add_argument("--max-iter", type=int, default=20000)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--check-tol", type=float, default=1e-5,
                        help="maximum allowed relative objective and absolute feasibility/delivery error")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gurobi-verbose", action="store_true")
    args = parser.parse_args()
    if args.check_tol <= 0:
        parser.error("--check-tol must be positive")
    data = build_instance(args.seed, args.demand_scale, args.max_od_pairs)
    print(f"Matrices: {data['matrix_paths'][0]}, {data['matrix_paths'][1]}")
    print(f"N={data['num_nodes']} M={len(data['edge_src'])} Q={len(data['batch_demand'])} "
          f"H={data['horizon']} seed={args.seed} demand_scale={args.demand_scale}")
    analytic = analytical_reference(data)
    print(f"Analytical optimum: {analytic['objective']:.10g}")
    results = {}
    if args.solver in ("gurobi", "both"):
        try:
            results["Gurobi"] = solve_gurobi(data, verbose=args.gurobi_verbose)
        except RuntimeError as exc:
            parser.exit(2, f"{exc}\n")
    if args.solver in ("pdhg", "both"):
        results["PDHG"] = solve_pdhg(data, args.max_iter, args.tol, args.device)
    for name, result in results.items():
        check = metrics(data, result)
        rel_gap = abs(check["objective"] - analytic["objective"]) / max(1.0, abs(analytic["objective"]))
        print(f"{name}: objective={check['objective']:.10g} relative_gap={rel_gap:.3e} "
              f"X_error_max={np.max(np.abs(result['X'] - analytic['X'])):.3e} "
              f"balance_max={check['balance_max']:.3e} "
              f"capacity_violation_max={check['capacity_violation_max']:.3e} "
              f"delivery_identity_max={check['delivery_identity_max']:.3e} "
              f"bounds_violation_max={check['bounds_violation_max']:.3e}")
        if name == "PDHG":
            print(f"PDHG iterations={result['info']['iterations']} converged={result['info']['converged']}")
        errors = (rel_gap, np.max(np.abs(result["X"] - analytic["X"])),
                  check["balance_max"], check["capacity_violation_max"],
                  check["delivery_identity_max"], check["bounds_violation_max"])
        passed = all(error <= args.check_tol for error in errors)
        print(f"{name} check: {'PASS' if passed else 'FAIL'} (tolerance={args.check_tol:g})")
        if not passed:
            raise SystemExit(1)
    if "Gurobi" in results and "PDHG" in results:
        gp, pd = results["Gurobi"], results["PDHG"]
        print(f"PDHG vs Gurobi: objective_abs_error={abs(metrics(data, pd)['objective'] - gp['objective']):.3e} "
              f"X_error_max={np.max(np.abs(pd['X'] - gp['X'])):.3e}")


if __name__ == "__main__":
    main()

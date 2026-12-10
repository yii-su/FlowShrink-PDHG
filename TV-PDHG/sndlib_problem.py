"""Build solver-ready GÉANT 18-hour and Germany50 1-hour TV-MCNF archives."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from abilene_problem import (
    ROOT,
    _jump_series,
    distances_km,
    factor_matrix,
    read_matrix,
    service_windows,
    shortest_path,
    validate_problem,
)


@dataclass(frozen=True)
class Dataset:
    default_start: str
    slot_seconds: int
    release_slots: int
    matrix_dir: str
    matrix_prefix: str


DATASETS = {
    "geant": Dataset(
        "20050504-1530", 900, 72,
        "directed-geant-uhlig-15min-over-4months-ALL-native",
        "demandMatrix-geant-uhlig-15min-",
    ),
    "germany50": Dataset(
        "20050215-0000", 300, 12,
        "directed-germany50-DFN-aggregated-5min-over-1day-native",
        "demandMatrix-germany50-DFN-5min-",
    ),
}
TIMESTAMP = "%Y%m%d-%H%M"


@dataclass(frozen=True)
class PreparedWindow:
    edge_src: np.ndarray
    edge_dst: np.ndarray
    tau: np.ndarray
    base_cost: np.ndarray
    base_capacity: np.ndarray
    batch_src: np.ndarray
    batch_dst: np.ndarray
    demand: np.ndarray
    release: np.ndarray
    weight: np.ndarray
    shortest_time: np.ndarray
    metadata: dict


def _static_shortest_cost(n, edge_src, edge_dst, base_cost):
    """All-pairs minimum costs, independently of time-shortest routes."""
    cost = np.full((n, n), np.inf)
    np.fill_diagonal(cost, 0.)
    cost[edge_src, edge_dst] = base_cost
    for k in range(n):
        np.minimum(cost, cost[:, k, None] + cost[None, k, :], out=cost)
    return cost


def prepare_window(dataset, *, start=None, rho=0.8, lambda_weight=10.,
                   travel_time_mode="distance"):
    """Read a complete OD window and calibrate the quantities shared by all cells."""
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from FlowShrink.sndlib_topology import read_sndlib_topology

    if not 0 < rho <= 1 or not np.isfinite(lambda_weight) or lambda_weight <= 0:
        raise ValueError("require 0 < rho <= 1 and finite lambda_weight > 0")
    if travel_time_mode not in ("hop", "distance"):
        raise ValueError("travel_time_mode must be hop or distance")

    spec = DATASETS[dataset]
    start = spec.default_start if start is None else start
    first = datetime.strptime(start, TIMESTAMP)
    if first.strftime(TIMESTAMP) != start:
        raise ValueError("start must be YYYYMMDD-HHMM")
    if 60 * first.minute % spec.slot_seconds:
        raise ValueError(f"{dataset} start must align to a {spec.slot_seconds // 60}-minute slot")

    data_dir = ROOT / "time_varying_data" / dataset
    topology_path = data_dir / f"sndlib-{dataset}.txt"
    topology = read_sndlib_topology(topology_path)
    node_ids = topology.node_ids
    node_idx = {name: i for i, name in enumerate(node_ids)}
    physical = sorted(tuple(sorted((node_idx[a], node_idx[b]))) for _, a, b in topology.links)
    if len(set(physical)) != len(physical) or any(u == v for u, v in physical):
        raise ValueError(f"Expected distinct non-loop physical links in {topology_path}")
    src, dst = np.asarray(sorted(physical + [(v, u) for u, v in physical]), dtype=np.int64).T
    length = distances_km(topology.node_coordinates, src, dst)
    if not np.isfinite(length).all() or np.any(length <= 0):
        raise ValueError(f"Expected positive link distances in {topology_path}")
    physical_lengths = np.sort(length[src < dst])
    q90 = float(physical_lengths[int(np.ceil(0.9 * len(physical))) - 1])
    scale = q90 / 2
    tau = (np.maximum(1, np.floor(length / scale + 0.5)).astype(np.int64)
           if travel_time_mode == "distance" else np.ones_like(src))
    base_cost = length / np.median(physical_lengths)

    delta = timedelta(seconds=spec.slot_seconds)
    stamps = [(first + r * delta).strftime(TIMESTAMP) for r in range(spec.release_slots)]
    paths = [data_dir / spec.matrix_dir / f"{spec.matrix_prefix}{stamp}.txt" for stamp in stamps]
    rows = []
    names = set(node_ids)
    for r, path in enumerate(paths):
        if not path.is_file():
            raise FileNotFoundError(f"Incomplete {dataset} window at {start}; missing {path}")
        matrix = read_matrix(path, names)
        positive = sorted((s, d, value) for (s, d), value in matrix.items() if s != d and value > 0)
        if not positive:
            raise ValueError(f"No positive non-diagonal demand in {path}")
        rows.extend((r, s, d, value) for s, d, value in positive)
    pairs = sorted({(s, d) for _, s, d, _ in rows})
    od_index = {pair: k for k, pair in enumerate(pairs)}
    release = np.fromiter((r for r, _, _, _ in rows), dtype=np.int64)
    bsrc = np.fromiter((node_idx[s] for _, s, _, _ in rows), dtype=np.int64)
    bdst = np.fromiter((node_idx[d] for _, _, d, _ in rows), dtype=np.int64)
    od = np.fromiter((od_index[s, d] for _, s, d, _ in rows), dtype=np.int64)
    amount = spec.slot_seconds * np.fromiter((rate for _, _, _, rate in rows), dtype=np.float64)
    reference = float(np.median(amount))
    demand = amount / reference

    adjacency = [[] for _ in node_ids]
    for e, (u, v, t) in enumerate(zip(src, dst, tau)):
        adjacency[u].append((int(v), e, t))
    routes = [shortest_path(node_idx[s], node_idx[d], adjacency) for s, d in pairs]
    od_times = np.asarray([t for t, _ in routes], dtype=np.int64)
    windows = service_windows(od_times)
    cost = _static_shortest_cost(len(node_ids), src, dst, base_cost)
    weights = lambda_weight * cost[bsrc, bdst] / demand

    # Reuse the capacity calibrated with all batches in every deadline cell.
    base_horizon = spec.release_slots - 1 + windows["base"]
    load = np.zeros((len(src), base_horizon))
    for quantity, k, r in zip(demand, od, release):
        t = r
        for e in routes[k][1]:
            load[e, t:t + tau[e]] += quantity
            t += tau[e]
    occupied = np.any(load > 0, axis=1)
    base_capacity = np.empty(len(src))
    for e in np.flatnonzero(occupied):
        base_capacity[e] = np.quantile(load[e, load[e] > 0], 0.75)
    base_capacity[~occupied] = np.median(base_capacity[occupied])
    base_capacity /= rho

    unique_tau, tau_counts = np.unique(tau, return_counts=True)
    metadata = {
        "protocol": f"{dataset}_{spec.release_slots * spec.slot_seconds // 3600}h_tv_mcnf_v1",
        "dataset": dataset,
        "topology_path": str(topology_path.relative_to(ROOT)),
        "matrix_paths": [str(p.relative_to(ROOT)) for p in paths],
        "start": start,
        "last_matrix": stamps[-1],
        "observation_end": (first + spec.release_slots * delta).strftime(TIMESTAMP),
        "slot_seconds": spec.slot_seconds,
        "release_slots": spec.release_slots,
        "num_nodes": len(node_ids),
        "physical_links": len(physical),
        "directed_arcs": len(src),
        "raw_demand_unit": "MBITPERSEC",
        "demand_reference_mbit": reference,
        "total_demand_mbit": float(amount.sum()),
        "total_demand": float(demand.sum()),
        "commodities": len(pairs),
        "travel_time_columns": "shared",
        "batches": len(rows),
        "rho": rho,
        "lambda_weight": lambda_weight,
        "travel_time_mode": travel_time_mode,
        "distance_source": "SNDlib topology coordinates; great-circle distance",
        "link_distance_km": {
            "min": float(physical_lengths[0]),
            "median": float(np.median(physical_lengths)),
            "q90_nearest_rank": q90,
            "max": float(physical_lengths[-1]),
        },
        "distance_km_per_slot": scale if travel_time_mode == "distance" else None,
        "travel_time_rounding": "half_up" if travel_time_mode == "distance" else None,
        "travel_time_arc_counts": dict(zip(map(str, unique_tau), map(int, tau_counts))),
        "service_windows": windows,
        "capacity_reference_deadline_slots": windows["base"],
    }
    return PreparedWindow(src, dst, tau, base_cost, base_capacity, bsrc, bdst,
                          demand, release, weights, od_times[od], metadata)


def build_problem(window, *, factor="static", seed=1):
    """Generate one Abilene-compatible problem from a calibrated window."""
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    cell = factor_matrix()[factor]
    deadline_slots = window.metadata["service_windows"][cell["deadline_level"]]
    horizon = window.metadata["release_slots"] - 1 + deadline_slots
    costs = _jump_series(window.base_cost, cell["pi_p"], cell["alpha_p"], (horizon, seed))
    capacities = _jump_series(window.base_capacity, cell["pi_c"], cell["alpha_c"],
                              (horizon, seed + 1_000_003))
    infeasible = window.shortest_time > deadline_slots
    infeasible_demand = float(window.demand[infeasible].sum())
    metadata = dict(
        window.metadata,
        horizon=horizon,
        factor=factor,
        cell=cell,
        seed=seed,
        deadline_slots=deadline_slots,
        deadline_infeasible_batches=int(infeasible.sum()),
        deadline_infeasible_demand=infeasible_demand,
        deadline_infeasible_demand_mbit=infeasible_demand * window.metadata["demand_reference_mbit"],
        cost_changes=int(np.count_nonzero(np.diff(costs, axis=1))),
        capacity_changes=int(np.count_nonzero(np.diff(capacities, axis=1))),
    )
    problem = {
        "num_nodes": np.asarray(metadata["num_nodes"], dtype=np.int64),
        "edge_src": window.edge_src,
        "edge_dst": window.edge_dst,
        "edge_cost": costs,
        "edge_capacity": capacities,
        "travel_time": window.tau[:, None],
        "batch_src": window.batch_src,
        "batch_dst": window.batch_dst,
        "batch_demand": window.demand,
        "batch_commodity": np.zeros(len(window.demand), dtype=np.int64),
        "release_time": window.release,
        "deadline": window.release + deadline_slots,
        "unmet_weight": window.weight,
        "horizon": np.asarray(horizon, dtype=np.int64),
        "metadata_json": np.asarray(json.dumps(metadata, ensure_ascii=False)),
    }
    validate_problem(problem)
    return problem


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--start", help="first matrix (YYYYMMDD-HHMM); 72 slots for GÉANT, 12 for Germany50")
    factors = parser.add_mutually_exclusive_group()
    factors.add_argument("--factor", choices=factor_matrix(), default="static")
    factors.add_argument("--all-factors", action="store_true")
    parser.add_argument("--seed", type=int, action="append", help="repeat for multiple seeds; default 1")
    parser.add_argument("--rho", type=float, default=0.8)
    parser.add_argument("--lambda-weight", type=float, default=10.)
    parser.add_argument("--travel-time-mode", choices=("distance", "hop"), default="distance")
    parser.add_argument("--list-factors", action="store_true")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output", type=Path, help="path for a single NPZ")
    output.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.list_factors:
        print(json.dumps(factor_matrix(), indent=2))
        return

    seeds = list(dict.fromkeys(args.seed or [1]))
    if args.dataset is None or (args.output is None and args.output_dir is None):
        parser.error("--dataset and --output or --output-dir are required")
    if min(seeds) < 0:
        parser.error("--seed must be nonnegative")
    if args.output is not None and (args.all_factors or len(seeds) > 1):
        parser.error("--all-factors and multiple seeds require --output-dir")
    if args.output is not None and args.output.suffix != ".npz":
        parser.error("--output must end in .npz")

    window = prepare_window(args.dataset, start=args.start, rho=args.rho,
                            lambda_weight=args.lambda_weight,
                            travel_time_mode=args.travel_time_mode)
    for factor in factor_matrix() if args.all_factors else (args.factor,):
        for seed in seeds:
            path = args.output or args.output_dir / f"{factor}-{args.travel_time_mode}-seed={seed}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            problem = build_problem(window, factor=factor, seed=seed)
            np.savez_compressed(path, **problem)
            print(path)


if __name__ == "__main__":
    main()

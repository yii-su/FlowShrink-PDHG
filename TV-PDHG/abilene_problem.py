"""Build and load Section 6.2 six-hour Abilene TV-MCNF problems.

A problem is one NPZ file shared unchanged by MOSEK and PDHG. Construction
never invokes a solver. The 72 observed matrices are five minutes apart.
"""
from __future__ import annotations

import argparse
import heapq
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "time_varying_data" / "abilene"
TOPOLOGY = DATA / "sndlib-abilene.txt"
MATRICES = DATA / "directed-abilene-zhang-5min-over-6months-ALL-native"
MATRIX_PREFIX = "demandMatrix-abilene-zhang-5min-"
ROW = re.compile(r"^\s*\S+\s*\(\s*(\S+)\s+(\S+)\s*\)\s+\S+\s+(\S+)")
KEYS = ("num_nodes", "edge_src", "edge_dst", "edge_cost", "edge_capacity",
        "travel_time", "batch_src", "batch_dst", "batch_demand",
        "batch_commodity", "release_time", "deadline", "unmet_weight", "horizon")
RELEASE_SLOTS = 72
SLOT_SECONDS = 300


def factor_matrix():
    """13 paired core cells plus two separate deadline sensitivity cells."""
    cells = [{"name": "static", "pi_p": 0., "alpha_p": 0.,
              "pi_c": 0., "alpha_c": 0., "deadline_level": "base"}]
    for family in ("cost", "capacity"):
        for probability in (0.1, 0.5):
            for amplitude in (0.1, 0.3):
                cell = dict(cells[0], name=f"{family}_p{probability}_a{amplitude}")
                cell[f"pi_{'p' if family == 'cost' else 'c'}"] = probability
                cell[f"alpha_{'p' if family == 'cost' else 'c'}"] = amplitude
                cells.append(cell)
    for probability, amplitude in ((0.1, 0.1), (0.1, 0.3),
                                   (0.5, 0.1), (0.5, 0.3)):
        cells.append({"name": f"joint_p{probability}_a{amplitude}",
                      "pi_p": probability, "alpha_p": amplitude,
                      "pi_c": probability, "alpha_c": amplitude,
                      "deadline_level": "base"})
    for level in ("tight", "wide"):
        cells.append(dict(cells[0], name=f"deadline_{level}",
                          deadline_level=level))
    return {cell["name"]: cell for cell in cells}


def read_matrix(path: Path, names: set[str]) -> dict[tuple[str, str], float]:
    """Strictly parse native SNDlib demands; reject malformed/missing matrices."""
    result = {}
    inside = found = False
    unit_ok = False
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped == "unit  = MBITPERSEC":
                unit_ok = True
            if stripped == "DEMANDS (":
                inside, found = True, True
                continue
            if inside and stripped == ")":
                break
            if not inside or not stripped or stripped.startswith("#"):
                continue
            match = ROW.match(line)
            if not match:
                raise ValueError(f"Malformed demand row in {path}: {stripped}")
            src, dst, raw = match.groups()
            if src not in names or dst not in names:
                raise ValueError(f"Unknown OD node in {path}: {src}, {dst}")
            value = float(raw)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid demand in {path}: {src}, {dst}, {raw}")
            if (src, dst) in result:
                raise ValueError(f"Duplicate OD in {path}: {src}, {dst}")
            result[src, dst] = value
    if not unit_ok or not found or not result:
        raise ValueError(f"Missing MBITPERSEC unit or demand rows: {path}")
    return result


def read_topology():
    """Read Abilene coordinates and undirected links from the shared parser."""
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from FlowShrink.sndlib_topology import read_sndlib_topology
    topology = read_sndlib_topology(TOPOLOGY)
    if not np.isfinite(topology.node_coordinates).all():
        raise ValueError("Abilene coordinates are required for cost construction")
    index = {name: i for i, name in enumerate(topology.node_ids)}
    edges = sorted({(index[u], index[v])
                    for _, a, b in topology.links for u, v in ((a, b), (b, a))})
    src, dst = np.asarray(edges, dtype=np.int64).T
    return topology, src, dst


def distances_km(coordinates, src, dst):
    """Great-circle distances from longitude/latitude, not planar degrees."""
    lon1, lat1 = np.deg2rad(coordinates[src]).T
    lon2, lat2 = np.deg2rad(coordinates[dst]).T
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0., 1.)))


def shortest_path(src: int, dst: int, adjacency):
    """Deterministic time-shortest path; edge id breaks equal-cost ties."""
    heap = [(0, (), src)]
    best = {src: (0, ())}
    while heap:
        distance, route, node = heapq.heappop(heap)
        if (distance, route) != best[node]:
            continue
        if node == dst:
            return distance, route
        for other, edge, tau in adjacency[node]:
            candidate = (distance + int(tau), route + (edge,))
            if other not in best or candidate < best[other]:
                best[other] = candidate
                heapq.heappush(heap, (*candidate, other))
    raise ValueError(f"Unreachable OD {src}->{dst}")


def service_windows(shortest_times):
    """Data-driven deadlines; base serves every reachable OD."""
    values = np.asarray(shortest_times, dtype=np.int64)
    tight = max(1, int(np.ceil(np.quantile(values, 0.75))))
    base = int(values.max())
    return {"tight": tight, "base": base, "wide": base + 2}


def _jump_series(base, probability, amplitude, seed):
    if not (0 <= probability <= 1 and 0 <= amplitude < 1):
        raise ValueError("probability and amplitude must be in [0,1] and [0,1)")
    h, random_seed = seed
    m = base.size
    rng = np.random.default_rng(random_seed)
    gates = rng.random((m, h-1))
    shocks = rng.uniform(-1., 1., (m, h-1))
    out = np.empty((m, h), dtype=np.float64)
    out[:, 0] = base
    for t in range(1, h):
        out[:, t] = np.where(gates[:, t-1] < probability,
                             base * (1 + amplitude * shocks[:, t-1]), out[:, t-1])
    return out


def build_problem(*, start="20040301-0000", factor="static", seed=1,
                  lambda_weight=10., rho=0.8, travel_time_mode="hop",
                  distance_km_per_slot=None, deadline_slots=None,
                  demand_reference=None):
    """Construct one complete 6-hour problem; caller chooses where to save it."""
    cells = factor_matrix()
    if factor not in cells:
        raise ValueError(f"Unknown factor {factor}; choices: {list(cells)}")
    if not (0 < rho <= 1 and lambda_weight > 0):
        raise ValueError("require 0 < rho <= 1 and lambda_weight > 0")
    if travel_time_mode not in ("hop", "distance"):
        raise ValueError("travel_time_mode must be hop or distance")
    try:
        first = datetime.strptime(start, "%Y%m%d-%H%M")
    except ValueError as exc:
        raise ValueError("start must be YYYYMMDD-HHMM") from exc
    if first.minute % 5:
        raise ValueError("start must align to a five-minute slot")

    topology, edge_src, edge_dst = read_topology()
    names = topology.node_ids
    paths = [MATRICES / f"{MATRIX_PREFIX}{(first + timedelta(minutes=5*r)):%Y%m%d-%H%M}.txt"
             for r in range(RELEASE_SLOTS)]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Six-hour window is incomplete; first missing: {missing[0]}")
    matrices = [read_matrix(path, set(names)) for path in paths]
    index = {name: i for i, name in enumerate(names)}
    pairs = sorted({pair for matrix in matrices for pair, value in matrix.items()
                    if pair[0] != pair[1] and value > 0})
    if not pairs:
        raise ValueError("No positive non-diagonal demand in window")
    rows = [(index[s], index[d], r, float(matrix.get((s, d), 0.)))
            for r, matrix in enumerate(matrices) for s, d in pairs
            if matrix.get((s, d), 0.) > 0]
    raw_rates = np.asarray([row[3] for row in rows])
    # MBITPERSEC -> Mbit per five-minute slot, then numerical normalization.
    raw_amount = raw_rates * SLOT_SECONDS
    reference = float(np.median(raw_amount) if demand_reference is None
                      else demand_reference)
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("demand_reference must be finite and positive")
    demand = raw_amount / reference

    length = distances_km(topology.node_coordinates, edge_src, edge_dst)
    if np.any(length <= 0):
        raise ValueError("Coordinates produced zero-length physical links")
    base_cost = length / np.median(length)
    if travel_time_mode == "hop":
        tau = np.ones(len(edge_src), dtype=np.int64)
    else:
        if (distance_km_per_slot is None or not np.isfinite(distance_km_per_slot)
                or distance_km_per_slot <= 0):
            raise ValueError("distance mode requires finite positive --distance-km-per-slot")
        tau = np.maximum(1, np.floor(length / distance_km_per_slot + 0.5)).astype(np.int64)
    adjacency = [[] for _ in names]
    for e, (u, v) in enumerate(zip(edge_src, edge_dst)):
        adjacency[int(u)].append((int(v), e, tau[e]))
    for neighbors in adjacency:
        neighbors.sort(key=lambda item: (item[0], item[1]))
    paths_by_od = [shortest_path(index[s], index[d], adjacency) for s, d in pairs]
    windows = service_windows([travel for travel, _ in paths_by_od])
    cell = cells[factor]
    L = windows[cell["deadline_level"]] if deadline_slots is None else int(deadline_slots)
    if L < 1:
        raise ValueError("deadline_slots must be positive")
    H = RELEASE_SLOTS - 1 + L
    q_map = {pair: k for k, pair in enumerate(pairs)}
    qk = np.asarray([q_map[names[s], names[d]] for s, d, _, _ in rows], dtype=np.int64)
    release = np.asarray([r for _, _, r, _ in rows], dtype=np.int64)
    bsrc = np.asarray([s for s, _, _, _ in rows], dtype=np.int64)
    bdst = np.asarray([d for _, d, _, _ in rows], dtype=np.int64)
    shortest_cost = np.asarray([sum(base_cost[e] for e in route)
                                for _, route in paths_by_od])
    weights = lambda_weight * shortest_cost[qk] / demand

    load = np.zeros((len(edge_src), H), dtype=np.float64)
    for quantity, k, r in zip(demand, qk, release):
        if paths_by_od[k][0] > L:
            continue
        t = int(r)
        for e in paths_by_od[k][1]:
            load[e, t:t+tau[e]] += quantity
            t += tau[e]
    occupied = [np.quantile(row[row > 0], 0.75) if np.any(row > 0) else np.nan
                for row in load]
    occupied = np.asarray(occupied)
    if not np.isfinite(occupied).any():
        raise ValueError("No deadline-feasible reference paths")
    occupied[~np.isfinite(occupied)] = np.median(occupied[np.isfinite(occupied)])
    base_capacity = occupied / rho

    # Independent streams; same seed gives paired gate/shock draws across cells.
    costs = _jump_series(base_cost, cell["pi_p"], cell["alpha_p"], (H, seed))
    capacities = _jump_series(base_capacity, cell["pi_c"], cell["alpha_c"],
                              (H, seed + 1_000_003))
    feasible = np.asarray([paths_by_od[k][0] <= L for k in qk])
    metadata = {
        "protocol": "abilene_6h_tv_mcnf_v1", "start": start, "slot_seconds": SLOT_SECONDS,
        "release_slots": RELEASE_SLOTS, "horizon": H, "factor": factor, "cell": cell,
        "seed": seed, "lambda_weight": lambda_weight, "rho": rho,
        "travel_time_mode": travel_time_mode, "distance_km_per_slot": distance_km_per_slot,
        "travel_time_rounding": "half_up" if travel_time_mode == "distance" else None,
        "deadline_slots": L, "service_windows": windows,
        "demand_reference_mbit": reference, "raw_demand_unit": "MBITPERSEC",
        "commodities": len(pairs), "batches": len(rows),
        "deadline_infeasible_batches": int(np.count_nonzero(~feasible)),
        "deadline_infeasible_demand": float(demand[~feasible].sum()),
        "matrix_paths": [str(path) for path in paths],
        "cost_changes": int(np.count_nonzero(np.diff(costs, axis=1))),
        "capacity_changes": int(np.count_nonzero(np.diff(capacities, axis=1))),
    }
    problem = {
        "num_nodes": np.asarray(len(names), dtype=np.int64),
        "edge_src": edge_src, "edge_dst": edge_dst,
        "edge_cost": costs, "edge_capacity": capacities,
        "travel_time": tau[:, None],
        "batch_src": bsrc, "batch_dst": bdst,
        "batch_demand": demand, "batch_commodity": np.zeros(len(rows), dtype=np.int64),
        "release_time": release, "deadline": release + L,
        "unmet_weight": weights, "horizon": np.asarray(H, dtype=np.int64),
        "metadata_json": np.asarray(json.dumps(metadata, ensure_ascii=False)),
    }
    validate_problem(problem)
    return problem


def validate_problem(problem):
    """Validate the shared file contract before either solver allocates memory."""
    missing = set(KEYS) - set(problem)
    if missing:
        raise ValueError(f"Problem is missing keys: {sorted(missing)}")
    n, h = int(problem["num_nodes"]), int(problem["horizon"])
    src, dst = np.asarray(problem["edge_src"]), np.asarray(problem["edge_dst"])
    m = len(src)
    q = len(problem["batch_demand"])
    if n < 2 or h < 1 or m == 0 or q == 0 or dst.shape != (m,):
        raise ValueError("Invalid graph or horizon")
    if np.any(src < 0) or np.any(dst < 0) or np.any(src >= n) or np.any(dst >= n):
        raise ValueError("Invalid edge endpoint")
    if np.asarray(problem["edge_cost"]).shape != (m, h):
        raise ValueError("edge_cost must have shape (M,H)")
    if np.asarray(problem["edge_capacity"]).shape != (m, h):
        raise ValueError("edge_capacity must have shape (M,H)")
    if np.asarray(problem["travel_time"]).shape[0] != m:
        raise ValueError("travel_time must have M rows")
    if not np.isfinite(problem["edge_cost"]).all() or np.any(problem["edge_cost"] < 0):
        raise ValueError("Invalid costs")
    if not np.isfinite(problem["edge_capacity"]).all() or np.any(problem["edge_capacity"] <= 0):
        raise ValueError("Invalid capacities")
    if np.any(problem["travel_time"] < 1):
        raise ValueError("Invalid travel times")
    for key in ("batch_src", "batch_dst", "batch_commodity", "release_time",
                "deadline", "unmet_weight"):
        if np.asarray(problem[key]).shape != (q,):
            raise ValueError(f"{key} must have Q entries")
    if np.any(problem["batch_src"] == problem["batch_dst"]):
        raise ValueError("Self OD is invalid")
    if np.any(problem["batch_demand"] <= 0) or not np.isfinite(problem["batch_demand"]).all():
        raise ValueError("Invalid demand")
    if np.any(problem["unmet_weight"] <= 0) or not np.isfinite(problem["unmet_weight"]).all():
        raise ValueError("Invalid unmet weights")
    if np.any(problem["release_time"] < 0) or np.any(problem["deadline"] > h) or np.any(problem["deadline"] < problem["release_time"]):
        raise ValueError("Invalid release/deadline")
    if np.any(problem["batch_commodity"] < 0) or np.any(problem["batch_commodity"] >= np.asarray(problem["travel_time"]).shape[1]):
        raise ValueError("Invalid commodity index")


def load_problem(path):
    with np.load(path, allow_pickle=False) as archive:
        problem = {key: archive[key] for key in archive.files}
    validate_problem(problem)
    return problem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="20040301-0000", help="first of 72 five-minute matrices, YYYYMMDD-HHMM")
    parser.add_argument("--factor", choices=factor_matrix(), default="static")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--rho", type=float, default=0.8)
    parser.add_argument("--lambda-weight", type=float, default=10.)
    parser.add_argument("--travel-time-mode", choices=("hop", "distance"), default="hop")
    parser.add_argument("--distance-km-per-slot", type=float,
                        help="km per five-minute slot in distance mode; round half up, minimum 1 slot")
    parser.add_argument("--deadline-slots", type=int)
    parser.add_argument("--demand-reference", type=float, help="normalizer in Mbit")
    parser.add_argument("--list-factors", action="store_true")
    parser.add_argument("--output", type=Path, help="output NPZ path")
    args = parser.parse_args()
    if args.list_factors:
        print(json.dumps(factor_matrix(), indent=2))
        return
    if args.output is None:
        parser.error("--output is required unless --list-factors is used")
    problem = build_problem(start=args.start, factor=args.factor, seed=args.seed,
                            lambda_weight=args.lambda_weight, rho=args.rho,
                            travel_time_mode=args.travel_time_mode,
                            distance_km_per_slot=args.distance_km_per_slot,
                            deadline_slots=args.deadline_slots,
                            demand_reference=args.demand_reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **problem)
    print(json.dumps(json.loads(str(problem["metadata_json"])), indent=2))


if __name__ == "__main__":
    main()

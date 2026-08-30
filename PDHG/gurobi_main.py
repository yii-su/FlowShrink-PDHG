"""Run the Gurobi ground-truth solver from the command line.

Examples:
    python PDHG/gurobi_main.py
    python PDHG/gurobi_main.py --N 1000 --k 20 --K 500 --seed 1 --scale 300
    python PDHG/gurobi_main.py --data data/siouxfalls_mcnf.npz --max-commodities 100
    python PDHG/gurobi_main.py --sndlib data/sndlib-abilene.txt --seed 1 --quiet
"""

import argparse
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=Warning)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import FlowShrink.utils as utils
import FlowShrink.sndlib_topology as sndlib_topology


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Gurobi for the MCNF instance as a ground-truth baseline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--N", type=int, default=1000, metavar="N", help="number of vertices"
    )
    parser.add_argument(
        "--k", type=int, default=20, metavar="k", help="number of neighbors"
    )
    parser.add_argument(
        "--K", type=int, default=500, metavar="K", help="number of commodities"
    )
    parser.add_argument("--seed", type=int, default=1, help="random seed")
    parser.add_argument("--scale", type=float, default=300.0, help="weight scale")
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument(
        "--data",
        type=str,
        default=None,
        help="converted .npz MCNF dataset; skips synthetic graph generation",
    )
    data_group.add_argument(
        "--sndlib",
        type=str,
        default=None,
        help="SNDlib native topology file; generates costs, capacities, OD, and demand",
    )
    parser.add_argument(
        "--sndlib-commodities",
        type=int,
        default=None,
        help="number of generated SNDlib commodities; omit to use all reachable OD pairs",
    )
    parser.add_argument(
        "--max-commodities",
        type=int,
        default=None,
        help="optional commodity prefix length for converted datasets",
    )
    parser.add_argument(
        "--demand-scale",
        type=float,
        default=1.0,
        help="multiply converted dataset demands by this factor",
    )
    parser.add_argument(
        "--mode",
        choices=("penalty", "hard_X", "supply_demand"),
        default="penalty",
        help="Gurobi model mode; use penalty to match PDHG",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="disable Gurobi solver log output",
    )
    return parser.parse_args()


def create_synthetic_data(num_nodes, k_neighbors, num_commodities, seed):
    adjacency = utils.create_base_network(num_nodes, k_neighbors, seed)
    adjacency = utils.ensure_weak_connectivity(adjacency, seed)
    A_inc, edge_cost = utils.adjacency_to_incidence(adjacency)
    commodities = utils.create_commodities(adjacency, num_commodities, 10.0, seed)
    capacity = utils.generate_capacity_constraints(
        A_inc, commodities, 1.0, 5.0, seed=seed
    )
    weights = utils.generate_weight(num_commodities, "vector", seed)
    return A_inc, edge_cost, commodities, capacity, weights


def create_data_from_arrays(
    adjacency,
    edge_src,
    edge_dst,
    edge_cost,
    edge_capacity,
    commodity_src,
    commodity_dst,
    commodity_demand,
    commodity_weight=None,
    demand_scale=1.0,
    max_commodities=None,
):
    """Create Gurobi input arrays from the shared MCNF array schema."""
    adjacency = np.asarray(adjacency, dtype=np.float64)
    edge_src = np.asarray(edge_src, dtype=np.int64)
    edge_dst = np.asarray(edge_dst, dtype=np.int64)
    edge_cost = np.asarray(edge_cost, dtype=np.float64)
    capacity = np.asarray(edge_capacity, dtype=np.float64)
    commodity_src = np.asarray(commodity_src, dtype=np.int64)
    commodity_dst = np.asarray(commodity_dst, dtype=np.int64)
    commodity_demand = np.asarray(commodity_demand, dtype=np.float64)
    weights = (
        np.asarray(commodity_weight, dtype=np.float64)
        if commodity_weight is not None
        else None
    )

    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    num_nodes = int(adjacency.shape[0])

    num_edges = edge_src.shape[0]
    if not (
        edge_dst.shape[0] == edge_cost.shape[0] == capacity.shape[0] == num_edges
    ):
        raise ValueError("edge arrays must have the same length")
    if num_edges == 0:
        raise ValueError("at least one edge is required")
    if np.any(edge_src < 0) or np.any(edge_dst < 0):
        raise ValueError("edge node indices must be non-negative")
    if np.any(edge_src >= num_nodes) or np.any(edge_dst >= num_nodes):
        raise ValueError("edge node indices are outside adjacency shape")
    if np.any(edge_cost <= 0.0):
        raise ValueError("edge costs must be positive")
    if np.any(capacity <= 0.0):
        raise ValueError("edge capacities must be positive")

    if max_commodities is not None:
        if max_commodities <= 0:
            raise ValueError("max_commodities must be positive")
        commodity_src = commodity_src[:max_commodities]
        commodity_dst = commodity_dst[:max_commodities]
        commodity_demand = commodity_demand[:max_commodities]
        if weights is not None:
            weights = weights[:max_commodities]

    num_commodities = commodity_src.shape[0]
    if not (
        commodity_dst.shape[0] == commodity_demand.shape[0] == num_commodities
    ):
        raise ValueError("commodity arrays must have the same length")
    if num_commodities == 0:
        raise ValueError("at least one commodity is required")
    if np.any(commodity_src < 0) or np.any(commodity_dst < 0):
        raise ValueError("commodity node indices must be non-negative")
    if np.any(commodity_src >= num_nodes) or np.any(commodity_dst >= num_nodes):
        raise ValueError("commodity node indices are outside adjacency shape")
    if np.any(commodity_src == commodity_dst):
        raise ValueError("commodity source and destination must differ")

    commodity_demand = commodity_demand * float(demand_scale)
    if np.any(commodity_demand <= 0.0):
        raise ValueError("commodity demands must be positive after scaling")

    if weights is None:
        weights = np.ones(num_commodities, dtype=np.float64)
    elif weights.shape[0] != num_commodities:
        raise ValueError("commodity_weight must match commodity count")
    if np.any(weights <= 0.0):
        raise ValueError("commodity weights must be positive")

    A_inc = np.zeros((num_nodes, num_edges), dtype=np.float64)
    edge_idx = np.arange(num_edges)
    A_inc[edge_src, edge_idx] = -1.0
    A_inc[edge_dst, edge_idx] = 1.0

    commodities = [
        (int(src), int(dst), float(demand))
        for src, dst, demand in zip(commodity_src, commodity_dst, commodity_demand)
    ]
    return A_inc, edge_cost, commodities, capacity, weights


def create_data_from_npz(
    path,
    demand_scale=1.0,
    max_commodities=None,
):
    """Load a converted real-world MCNF dataset saved by scripts/convert_siouxfalls.py."""
    required = {
        "adjacency",
        "edge_src",
        "edge_dst",
        "edge_cost",
        "edge_capacity",
        "commodity_src",
        "commodity_dst",
        "commodity_demand",
    }
    with np.load(path, allow_pickle=False) as data:
        missing = sorted(required.difference(data.files))
        if missing:
            raise ValueError(f"missing arrays in {path}: {missing}")

        adjacency = np.asarray(data["adjacency"], dtype=np.float64)
        edge_src = np.asarray(data["edge_src"], dtype=np.int64)
        edge_dst = np.asarray(data["edge_dst"], dtype=np.int64)
        edge_cost = np.asarray(data["edge_cost"], dtype=np.float64)
        capacity = np.asarray(data["edge_capacity"], dtype=np.float64)
        commodity_src = np.asarray(data["commodity_src"], dtype=np.int64)
        commodity_dst = np.asarray(data["commodity_dst"], dtype=np.int64)
        commodity_demand = np.asarray(data["commodity_demand"], dtype=np.float64)
        weights = (
            np.asarray(data["commodity_weight"], dtype=np.float64)
            if "commodity_weight" in data.files
            else None
        )

    return create_data_from_arrays(
        adjacency=adjacency,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_cost=edge_cost,
        edge_capacity=capacity,
        commodity_src=commodity_src,
        commodity_dst=commodity_dst,
        commodity_demand=commodity_demand,
        commodity_weight=weights,
        demand_scale=demand_scale,
        max_commodities=max_commodities,
    )


def create_data_from_sndlib(
    path,
    num_commodities=None,
    seed=1,
    max_demand=10.0,
    capacity_factor_min=1.0,
    capacity_factor_max=5.0,
    capacity_strategy="uniform",
):
    """Create Gurobi inputs from an SNDlib native topology file."""
    instance = sndlib_topology.create_sndlib_mcnf_instance(
        path=path,
        num_commodities=num_commodities,
        seed=seed,
        max_demand=max_demand,
        capacity_factor_min=capacity_factor_min,
        capacity_factor_max=capacity_factor_max,
        capacity_strategy=capacity_strategy,
    )
    return create_data_from_arrays(
        adjacency=instance["adjacency"],
        edge_src=instance["edge_src"],
        edge_dst=instance["edge_dst"],
        edge_cost=instance["edge_cost"],
        edge_capacity=instance["edge_capacity"],
        commodity_src=instance["commodity_src"],
        commodity_dst=instance["commodity_dst"],
        commodity_demand=instance["commodity_demand"],
        commodity_weight=instance["commodity_weight"],
    )


def calculate_objective(x, X, weight_vector, commodities, p, scale, mode):
    if x is None:
        return float("inf")

    linear_cost = float(np.dot(p, np.sum(x, axis=1)))
    if mode == "penalty":
        if X is None:
            return float("inf")
        d = np.array([commodity[2] for commodity in commodities], dtype=np.float64)
        weights = np.asarray(weight_vector, dtype=np.float64) * float(scale)
        penalty = float(np.sum(weights * np.square(X - d)))
        return penalty + linear_cost
    return linear_cost


def main():
    args = parse_args()

    if args.data is None and args.sndlib is None:
        A, p, commodities, capacity, W = create_synthetic_data(
            args.N, args.k, args.K, args.seed
        )
        dataset_desc = (
            f"vertices={args.N}, neighbors={args.k}, arcs(edges)={A.shape[1]}, "
            f"commodities={len(commodities)}, seed={args.seed}"
        )
    elif args.data is not None:
        A, p, commodities, capacity, W = create_data_from_npz(
            args.data,
            demand_scale=args.demand_scale,
            max_commodities=args.max_commodities,
        )
        dataset_desc = (
            f"dataset={args.data}, vertices={A.shape[0]}, arcs(edges)={A.shape[1]}, "
            f"commodities={len(commodities)}, demand_scale={args.demand_scale}"
        )
    else:
        A, p, commodities, capacity, W = create_data_from_sndlib(
            args.sndlib,
            num_commodities=args.sndlib_commodities,
            seed=args.seed,
        )
        dataset_desc = (
            f"sndlib={args.sndlib}, vertices={A.shape[0]}, arcs(edges)={A.shape[1]}, "
            f"commodities={len(commodities)}, seed={args.seed}"
        )

    print(
        f"{dataset_desc}, scale={args.scale}, mode={args.mode}, "
        f"verbose={not args.quiet}",
        flush=True,
    )

    import FlowShrink.solver as solver

    result_gurobi = solver.solve_mcnf_gurobi_cost(
        A,
        p,
        commodities,
        capacity,
        W=W,
        w_scale=args.scale,
        verbose=not args.quiet,
        mode=args.mode,
    )

    recomputed_objective = calculate_objective(
        result_gurobi["x"],
        result_gurobi["X"],
        W,
        commodities,
        p,
        args.scale,
        args.mode,
    )
    print(f"Gurobi status: {result_gurobi['status']}")
    print(f"Gurobi total time: {result_gurobi['solve_time']}")
    print(f"Gurobi objective: {result_gurobi['objective']}")
    print(f"Gurobi recomputed objective: {recomputed_objective}")


if __name__ == "__main__":
    main()

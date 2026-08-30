"""Run the MPAX solver from the command line.

Examples:
    python MPAX/main.py
    python MPAX/main.py --N 1000 --k 20 --K 1000 --seed 3 --scale 300
    python MPAX/main.py --data data/siouxfalls_mcnf.npz --max-commodities 100
    python MPAX/main.py --sndlib data/sndlib-newyork.txt --seed 1
"""

import argparse
import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from .mcnf_mpax_solver import MPAXSolver
except ImportError:
    from mcnf_mpax_solver import MPAXSolver


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run MPAX for the MCNF instance.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--N", type=int, default=1000, metavar="N", help="number of vertices"
    )
    parser.add_argument(
        "--k", type=int, default=20, metavar="k", help="number of neighbors"
    )
    parser.add_argument(
        "--K", type=int, default=1000, metavar="K", help="number of commodities"
    )
    parser.add_argument("--seed", type=int, default=3, help="random seed")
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
    return parser.parse_args()


def calculate_objective(x, X, weight_vector, d, p):
    partial_delivery_penalty = np.dot(weight_vector, np.square(X - d))
    p_tilde = np.tile(p, len(d))
    delivery_cost = np.dot(p_tilde, x)
    result = partial_delivery_penalty + delivery_cost
    return result


def main():
    args = parse_args()

    model = MPAXSolver()
    if args.data is None and args.sndlib is None:
        A_inc, c, d, f_list, p, W = model.create_data(
            num_nodes=args.N,
            k_neighbors=args.k,
            num_commodities=args.K,
            seed=args.seed,
            scale=args.scale,
        )
        dataset_desc = (
            f"vertices={args.N}, neighbors={args.k}, arcs(edges)={model.M}, "
            f"commodities={args.K}, seed={args.seed}"
        )
    elif args.data is not None:
        A_inc, c, d, f_list, p, W = model.create_data_from_npz(
            args.data,
            scale=args.scale,
            demand_scale=args.demand_scale,
            max_commodities=args.max_commodities,
        )
        dataset_desc = (
            f"dataset={args.data}, vertices={model.N}, arcs(edges)={model.M}, "
            f"commodities={model.K}, demand_scale={args.demand_scale}"
        )
    else:
        A_inc, c, d, f_list, p, W = model.create_data_from_sndlib(
            args.sndlib,
            num_commodities=args.sndlib_commodities,
            seed=args.seed,
            scale=args.scale,
        )
        dataset_desc = (
            f"sndlib={args.sndlib}, vertices={model.N}, arcs(edges)={model.M}, "
            f"commodities={model.K}, seed={args.seed}"
        )

    print(f"\n=== {dataset_desc}, scale={args.scale} ===", flush=True)
    x_opt, X_opt = model.solve_mcnf_with_mpax(A_inc, c, d, f_list, p, W)

    print(f"MPAX objective: {calculate_objective(x_opt, X_opt, W, d, p)}")


if __name__ == "__main__":
    main()

"""Run the PDHG warm-start solver from the command line.

Examples:
    python PDHG/main.py
    python PDHG/main.py --N 1000 --k 20 --K 500 --seed 1 --scale 300 \
        --dtype float64 --device cuda:0 --warm_start true
    python PDHG/main.py --N 1000 --k 20 --K 500 --device cuda:0 --no-warm-start
    python PDHG/main.py --data data/siouxfalls_mcnf.npz --device cuda:0 --rel-res
    python PDHG/main.py --sndlib data/sndlib-abilene.txt --seed 1 --batches 10
"""

import argparse
import os
import sys
import warnings

import torch

warnings.filterwarnings("ignore", category=Warning)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from .rapdhg_warm_start import MCNFPDHGWARMSTART
except ImportError:
    from rapdhg_warm_start import MCNFPDHGWARMSTART


def parse_dtype(value):
    dtype_aliases = {
        "32": torch.float32,
        "float": torch.float32,
        "float32": torch.float32,
        "fp32": torch.float32,
        "64": torch.float64,
        "double": torch.float64,
        "float64": torch.float64,
        "fp64": torch.float64,
    }
    normalized = value.lower().removeprefix("torch.")
    if normalized not in dtype_aliases:
        raise argparse.ArgumentTypeError(
            "dtype must be one of: float32, float64, fp32, fp64, double"
        )
    return dtype_aliases[normalized]


def parse_bool(value):
    if isinstance(value, bool):
        return value
    normalized = value.lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(
        "warm_start must be a boolean: true/false, yes/no, 1/0"
    )


def parse_positive_int(value):
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("batches must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("batches must be a positive integer")
    return parsed


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run PDHG for the MCNF instance.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--N", type=int, default=100, metavar="N", help="number of vertices"
    )
    parser.add_argument(
        "--k", type=int, default=10, metavar="k", help="number of neighbors"
    )
    parser.add_argument(
        "--K", type=int, default=50, metavar="K", help="number of commodities"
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
        "--dtype",
        type=parse_dtype,
        default=torch.float64,
        help="torch dtype: float32/float64/fp32/fp64/double",
    )
    parser.add_argument(
        "--device",
        type=torch.device,
        default=torch.device("cuda:0"),
        help="torch device, e.g. cpu, cuda:0, cuda:1",
    )
    parser.add_argument(
        "--warm-start",
        "--warm_start",
        dest="warm_start",
        type=parse_bool,
        nargs="?",
        const=True,
        default=True,
        help="enable warm start",
    )
    parser.add_argument(
        "--no-warm-start",
        dest="warm_start",
        action="store_false",
        help="disable warm start",
    )
    parser.add_argument(
        "--batches",
        type=parse_positive_int,
        default=10,
        help="number of demand batches used by MWU warm start routing",
    )
    residual_group = parser.add_mutually_exclusive_group()
    residual_group.add_argument(
        "--abs-res",
        dest="residual_mode",
        action="store_const",
        const="abs",
        help="use absolute primal/dual residuals for convergence",
    )
    residual_group.add_argument(
        "--rel-res",
        dest="residual_mode",
        action="store_const",
        const="rel",
        help="use scale-invariant relative primal/dual residuals for convergence",
    )
    parser.set_defaults(residual_mode="abs")
    return parser.parse_args()


def calculate_objective(x, X, weight_vector, d, p, num_edges, num_commodities):
    partial_delivery_penalty = torch.sum(weight_vector * torch.square(X - d))
    delivery_cost = torch.dot(
        p, torch.sum(x.reshape(num_edges, num_commodities), dim=1)
    )
    result = partial_delivery_penalty + delivery_cost
    return result


def main():
    args = parse_args()

    model = MCNFPDHGWARMSTART(args.dtype, device=args.device)
    if args.data is None and args.sndlib is None:
        _, num_edges = model.create_data(
            args.N, args.k, args.K, seed=args.seed, scale=args.scale
        )
        dataset_desc = (
            f"vertices={args.N}, neighbors={args.k}, arcs(edges)={num_edges}, "
            f"commodities={args.K}, seed={args.seed}"
        )
    elif args.data is not None:
        _, num_edges = model.create_data_from_npz(
            args.data,
            scale=args.scale,
            demand_scale=args.demand_scale,
            max_commodities=args.max_commodities,
        )
        dataset_desc = (
            f"dataset={args.data}, vertices={model.N}, arcs(edges)={num_edges}, "
            f"commodities={model.K}, demand_scale={args.demand_scale}"
        )
    else:
        _, num_edges = model.create_data_from_sndlib(
            args.sndlib,
            num_commodities=args.sndlib_commodities,
            seed=args.seed,
            scale=args.scale,
        )
        dataset_desc = (
            f"sndlib={args.sndlib}, vertices={model.N}, arcs(edges)={num_edges}, "
            f"commodities={model.K}, seed={args.seed}"
        )

    print(
        f"{dataset_desc}, scale={args.scale}, "
        f"dtype={args.dtype}, device={args.device}, warm_start={args.warm_start}, "
        f"warm_start_batches={args.batches}, residual_mode={args.residual_mode}"
    )
    x0, X0, Y0 = model.make_initials(
        warm_start=args.warm_start, warm_start_batches=args.batches
    )
    model.pdhg_step_fn = torch.compile(model.pdhg_step_fn, dynamic=True)
    x_pdhg, X_pdhg, Y = model.pdhg_solve(
        x0, X0, Y0, residual_mode=args.residual_mode
    )

    result = calculate_objective(
        x_pdhg, X_pdhg, model.W, model.d, model.p, num_edges, model.K
    )
    print(f"PDHG objective: {result}")


if __name__ == "__main__":
    main()

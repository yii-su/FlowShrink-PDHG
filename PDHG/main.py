"""Run the PDHG warm-start solver from the command line.

Examples:
    python PDHG/main.py
    python PDHG/main.py --N 1000 --k 20 --K 500 --seed 1 --scale 300 \
        --dtype float64 --device cuda:0 --warm_start true --warm-start-batches auto --warm-start-alpha auto --no-warm-start-alpha-probe
    python PDHG/main.py --N 1000 --k 20 --K 500 --device cuda:0 --no-warm-start
    python PDHG/main.py --data data/siouxfalls_mcnf.npz --device cuda:0 --rel-res

    # Automatic primal-dual warm start with diagnostics and alpha probing.
    python PDHG/main.py \
        --data data/chicago_sketch_mcnf.npz --scale 300 \
        --dtype float64 --device cuda:0 --warm-start true --rel-res \
        --warm-start-batches auto --warm-start-alpha auto \
        --warm-start-alpha-probe-steps 1

    # Reproduce a fixed dual scale and skip the alpha probe.
    python PDHG/main.py \
        --data data/chicago_sketch_mcnf.npz --scale 300 \
        --dtype float64 --device cuda:0 --warm-start true --rel-res \
        --warm-start-batches 20 --warm-start-alpha 0.1 \
        --no-warm-start-alpha-probe

    python PDHG/main.py \
        --data data/chicago_sketch_mcnf.npz --scale 300 \
        --dtype float64 --device cuda:0 --warm-start true --rel-res \
        --warm-start-batches auto --warm-start-alpha auto \
        --no-warm-start-alpha-probe

Warm-start options:
    --warm-start-batches auto|N         adaptive or fixed MWU routing batches
    --warm-start-alpha auto|FLOAT       automatic or fixed dual scale
    --warm-start-alpha-probe-steps N    PDHG probe steps per alpha candidate
    --no-warm-start-alpha-probe         use the flow-weighted alpha directly
    --warm-start-final-scale auto|FLOAT adaptive or fixed primal final scale
    --no-warm-start-diagnostics         suppress warm-start diagnostics

PDHG options:
    --check-interval N                  residual check interval away from tolerance
    --near-tol-check-interval N         residual check interval after near-tol
    --near-tol-check-factor FLOAT       near-tol threshold multiplier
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


def parse_warm_start_alpha(value):
    normalized = value.lower()
    if normalized == "auto":
        return "auto"
    try:
        alpha = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "warm start alpha must be 'auto' or a non-negative float"
        ) from exc
    if alpha < 0.0:
        raise argparse.ArgumentTypeError("warm start alpha must be non-negative")
    return alpha


def parse_warm_start_batches(value):
    normalized = value.lower()
    if normalized == "auto":
        return "auto"
    try:
        batches = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "warm start batches must be 'auto' or a positive integer"
        ) from exc
    if batches <= 0:
        raise argparse.ArgumentTypeError("warm start batches must be positive")
    return batches


def parse_warm_start_final_scale(value):
    normalized = value.lower()
    if normalized == "auto":
        return "auto"
    try:
        scale = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "warm start final scale must be 'auto' or a positive float"
        ) from exc
    if scale <= 0.0:
        raise argparse.ArgumentTypeError("warm start final scale must be positive")
    return scale


def parse_positive_int(value):
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive integer") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return result


def parse_near_tol_check_factor(value):
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "near-tol check factor must be a float >= 1.0"
        ) from exc
    if result < 1.0:
        raise argparse.ArgumentTypeError(
            "near-tol check factor must be a float >= 1.0"
        )
    return result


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
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="converted .npz MCNF dataset; skips synthetic graph generation",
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
        "--warm-start-batches",
        type=parse_warm_start_batches,
        default="auto",
        help="adaptive or fixed number of MWU routing batches used by warm start",
    )
    parser.add_argument(
        "--warm-start-alpha",
        type=parse_warm_start_alpha,
        default="auto",
        help="dual warm-start scale: 'auto' or a non-negative float",
    )
    parser.add_argument(
        "--warm-start-alpha-probe-steps",
        type=int,
        default=1,
        help="PDHG probe steps per candidate for automatic dual alpha selection",
    )
    parser.add_argument(
        "--no-warm-start-alpha-probe",
        dest="warm_start_alpha_probe_steps",
        action="store_const",
        const=0,
        help="disable automatic alpha probe and use the flow-weighted alpha directly",
    )
    parser.add_argument(
        "--warm-start-final-scale",
        type=parse_warm_start_final_scale,
        default="auto",
        help="primal warm-start scale: 'auto' from final max load/cap or a positive float",
    )
    parser.add_argument(
        "--no-warm-start-diagnostics",
        dest="warm_start_diagnostics",
        action="store_false",
        help="suppress warm-start diagnostics",
    )
    parser.set_defaults(warm_start_diagnostics=True)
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
    parser.set_defaults(residual_mode="rel")
    parser.add_argument(
        "--check-interval",
        type=parse_positive_int,
        default=300,
        help="PDHG residual check interval before residuals are near tolerance",
    )
    parser.add_argument(
        "--near-tol-check-interval",
        type=parse_positive_int,
        default=50,
        help="PDHG residual check interval after residuals enter near-tol range",
    )
    parser.add_argument(
        "--near-tol-check-factor",
        type=parse_near_tol_check_factor,
        default=5.0,
        help="activate near-tol checks when max selected residual is below this multiple of tol",
    )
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
    if args.data is None:
        _, num_edges = model.create_data(
            args.N, args.k, args.K, seed=args.seed, scale=args.scale
        )
        dataset_desc = (
            f"vertices={args.N}, neighbors={args.k}, arcs(edges)={num_edges}, "
            f"commodities={args.K}, seed={args.seed}"
        )
    else:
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

    print(
        f"{dataset_desc}, scale={args.scale}, "
        f"dtype={args.dtype}, device={args.device}, warm_start={args.warm_start}, "
        f"residual_mode={args.residual_mode}"
    )
    print(
        "pdhg_config="
        f"check_interval={args.check_interval}, "
        f"near_tol_check_interval={args.near_tol_check_interval}, "
        f"near_tol_check_factor={args.near_tol_check_factor}"
    )
    if args.warm_start:
        print(
            "warm_start_config="
            f"batches={args.warm_start_batches}, "
            f"alpha={args.warm_start_alpha}, "
            f"alpha_probe_steps={args.warm_start_alpha_probe_steps}, "
            f"final_scale={args.warm_start_final_scale}, "
            f"diagnostics={args.warm_start_diagnostics}"
        )
    x0, X0, Y0 = model.make_initials(
        warm_start=args.warm_start,
        warm_start_batches=args.warm_start_batches,
        warm_start_alpha=args.warm_start_alpha,
        warm_start_alpha_probe_steps=args.warm_start_alpha_probe_steps,
        warm_start_final_scale=args.warm_start_final_scale,
        warm_start_diagnostics=args.warm_start_diagnostics,
    )
    model.pdhg_step_fn = torch.compile(model.pdhg_step_fn, dynamic=True)
    x_pdhg, X_pdhg, Y = model.pdhg_solve(
        x0,
        X0,
        Y0,
        check_interval=args.check_interval,
        near_tol_check_interval=args.near_tol_check_interval,
        near_tol_check_factor=args.near_tol_check_factor,
        residual_mode=args.residual_mode,
    )

    result = calculate_objective(
        x_pdhg, X_pdhg, model.W, model.d, model.p, num_edges, model.K
    )
    print(f"PDHG objective: {result}")


if __name__ == "__main__":
    main()

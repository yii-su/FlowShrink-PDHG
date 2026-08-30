#!/usr/bin/env python3
"""Create solver-ready MCNF .npz files from SNDlib native topologies."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from FlowShrink import sndlib_topology


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = sorted((REPO_ROOT / "data").glob("sndlib-*.txt"))
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert SNDlib topology-only native files into MCNF .npz data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "inputs",
        type=Path,
        nargs="*",
        default=DEFAULT_INPUTS,
        help="SNDlib native files; defaults to data/sndlib-*.txt",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--num-commodities",
        type=int,
        default=None,
        help="generated commodity count; omit for all reachable ordered OD pairs",
    )
    parser.add_argument("--max-demand", type=float, default=10.0)
    parser.add_argument("--cost-min", type=float, default=0.5)
    parser.add_argument("--cost-max", type=float, default=5.0)
    parser.add_argument("--capacity-factor-min", type=float, default=1.0)
    parser.add_argument("--capacity-factor-max", type=float, default=5.0)
    parser.add_argument(
        "--capacity-strategy",
        choices=("uniform", "scaled_uniform", "demand_proportional"),
        default="uniform",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.inputs:
        raise SystemExit("no SNDlib native files were provided or found")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for input_path in args.inputs:
        instance = sndlib_topology.create_sndlib_mcnf_instance(
            input_path,
            num_commodities=args.num_commodities,
            seed=args.seed,
            max_demand=args.max_demand,
            cost_min=args.cost_min,
            cost_max=args.cost_max,
            capacity_factor_min=args.capacity_factor_min,
            capacity_factor_max=args.capacity_factor_max,
            capacity_strategy=args.capacity_strategy,
        )
        dataset_name = str(instance["dataset_name"])
        commodity_tag = (
            "allpairs" if args.num_commodities is None else f"K{args.num_commodities}"
        )
        output_path = (
            args.output_dir / f"{dataset_name}_mcnf_seed{args.seed}_{commodity_tag}.npz"
        )
        sndlib_topology.save_sndlib_mcnf_instance(output_path, instance)
        metadata = json.loads(str(instance["metadata_json"]))
        print(
            "wrote {path}: nodes={nodes}, arcs={arcs}, commodities={commodities}".format(
                path=output_path,
                nodes=metadata["num_nodes"],
                arcs=metadata["num_directed_edges"],
                commodities=metadata["num_commodities"],
            )
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Convert the TNTP SiouxFalls network into the PDHG MCNF npz format."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = REPO_ROOT.parent / "TNTP" / "SiouxFalls"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "siouxfalls_mcnf.npz"


def _parse_metadata_int(line):
    match = re.search(r">\s*([0-9]+)", line)
    return int(match.group(1)) if match else None


def read_siouxfalls_net(path, cost_field):
    columns = [
        "init_node",
        "term_node",
        "capacity",
        "length",
        "free_flow_time",
        "b",
        "power",
        "speed",
        "toll",
        "link_type",
    ]
    edges = []
    num_nodes = None
    in_data = False

    with Path(path).open() as fp:
        for raw_line in fp:
            line = raw_line.strip()
            if not line:
                continue
            if line.upper().startswith("<NUMBER OF NODES>"):
                num_nodes = _parse_metadata_int(line)
                continue
            if line.upper().startswith("<END OF METADATA>"):
                in_data = True
                continue
            if not in_data or line.startswith("~"):
                continue

            record_text = line.split(";", 1)[0].strip()
            if not record_text:
                continue
            parts = record_text.split()
            if len(parts) < len(columns):
                raise ValueError(f"invalid network row in {path}: {raw_line!r}")

            row = dict(zip(columns, parts))
            src = int(row["init_node"]) - 1
            dst = int(row["term_node"]) - 1
            edges.append(
                {
                    "src": src,
                    "dst": dst,
                    "capacity": float(row["capacity"]),
                    "length": float(row["length"]),
                    "free_flow_time": float(row["free_flow_time"]),
                    "cost": float(row[cost_field]),
                }
            )

    if not edges:
        raise ValueError(f"no edges found in {path}")
    if num_nodes is None:
        num_nodes = max(max(edge["src"], edge["dst"]) for edge in edges) + 1

    return num_nodes, edges


def read_siouxfalls_od_csv(path):
    commodities = []
    with Path(path).open(newline="") as fp:
        reader = csv.DictReader(fp)
        required = {"O", "D", "Ton"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} must contain columns {sorted(required)}")
        for row in reader:
            demand = float(row["Ton"])
            if demand <= 0.0:
                continue
            src = int(row["O"]) - 1
            dst = int(row["D"]) - 1
            if src == dst:
                continue
            commodities.append((src, dst, demand))

    if not commodities:
        raise ValueError(f"no positive OD demands found in {path}")
    return commodities


def build_instance(
    num_nodes,
    edges,
    commodities,
    cost_field,
    capacity_scale,
    demand_scale,
):
    edge_src = np.array([edge["src"] for edge in edges], dtype=np.int64)
    edge_dst = np.array([edge["dst"] for edge in edges], dtype=np.int64)
    edge_cost = np.array([edge["cost"] for edge in edges], dtype=np.float64)
    edge_capacity = (
        np.array([edge["capacity"] for edge in edges], dtype=np.float64)
        * float(capacity_scale)
    )
    edge_length = np.array([edge["length"] for edge in edges], dtype=np.float64)
    edge_free_flow_time = np.array(
        [edge["free_flow_time"] for edge in edges], dtype=np.float64
    )

    commodity_src = np.array([item[0] for item in commodities], dtype=np.int64)
    commodity_dst = np.array([item[1] for item in commodities], dtype=np.int64)
    commodity_demand = (
        np.array([item[2] for item in commodities], dtype=np.float64)
        * float(demand_scale)
    )

    if np.any(edge_src < 0) or np.any(edge_dst < 0):
        raise ValueError("edge node ids must be positive before zero-based conversion")
    if np.any(commodity_src < 0) or np.any(commodity_dst < 0):
        raise ValueError("OD node ids must be positive before zero-based conversion")
    if np.any(edge_src >= num_nodes) or np.any(edge_dst >= num_nodes):
        raise ValueError("edge node id exceeds number of nodes")
    if np.any(commodity_src >= num_nodes) or np.any(commodity_dst >= num_nodes):
        raise ValueError("OD node id exceeds number of nodes")
    if np.any(edge_cost <= 0.0):
        raise ValueError("edge costs must be positive")
    if np.any(edge_capacity <= 0.0):
        raise ValueError("edge capacities must be positive")
    if np.any(commodity_demand <= 0.0):
        raise ValueError("commodity demands must be positive")

    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    for idx, (src, dst, cost) in enumerate(zip(edge_src, edge_dst, edge_cost)):
        if adjacency[src, dst] != 0.0:
            raise ValueError(f"duplicate directed edge {src + 1}->{dst + 1} at {idx}")
        adjacency[src, dst] = cost

    num_edges = edge_src.shape[0]
    A_inc = np.zeros((num_nodes, num_edges), dtype=np.float64)
    edge_idx = np.arange(num_edges)
    A_inc[edge_src, edge_idx] = -1.0
    A_inc[edge_dst, edge_idx] = 1.0

    metadata = {
        "dataset": "SiouxFalls",
        "source": "TNTP SiouxFalls",
        "cost_field": cost_field,
        "node_index_base": 0,
        "capacity_scale": float(capacity_scale),
        "demand_scale": float(demand_scale),
        "num_nodes": int(num_nodes),
        "num_edges": int(num_edges),
        "num_commodities": int(commodity_src.shape[0]),
        "total_demand": float(commodity_demand.sum()),
    }

    return {
        "schema_version": np.array(1, dtype=np.int64),
        "dataset_name": np.array("SiouxFalls"),
        "metadata_json": np.array(json.dumps(metadata, sort_keys=True)),
        "num_nodes": np.array(num_nodes, dtype=np.int64),
        "node_ids": np.arange(1, num_nodes + 1, dtype=np.int64),
        "adjacency": adjacency,
        "A_inc": A_inc,
        "edge_id": np.arange(num_edges, dtype=np.int64),
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_cost": edge_cost,
        "edge_capacity": edge_capacity,
        "edge_length": edge_length,
        "edge_free_flow_time": edge_free_flow_time,
        "commodity_src": commodity_src,
        "commodity_dst": commodity_dst,
        "commodity_demand": commodity_demand,
        "commodity_weight": np.ones(commodity_src.shape[0], dtype=np.float64),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert TNTP SiouxFalls data to the PDHG MCNF npz format.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--net-file", type=Path, default=None)
    parser.add_argument("--od-file", type=Path, default=None)
    parser.add_argument(
        "--cost-field",
        choices=("free_flow_time", "length"),
        default="free_flow_time",
        help="network field used as the linear edge cost p",
    )
    parser.add_argument("--capacity-scale", type=float, default=1.0)
    parser.add_argument("--demand-scale", type=float, default=1.0)
    return parser.parse_args()


def main():
    args = parse_args()
    net_file = args.net_file or args.input_dir / "SiouxFalls_net.tntp"
    od_file = args.od_file or args.input_dir / "CSV-data" / "SiouxFalls_od.csv"

    num_nodes, edges = read_siouxfalls_net(net_file, args.cost_field)
    commodities = read_siouxfalls_od_csv(od_file)
    instance = build_instance(
        num_nodes=num_nodes,
        edges=edges,
        commodities=commodities,
        cost_field=args.cost_field,
        capacity_scale=args.capacity_scale,
        demand_scale=args.demand_scale,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **instance)
    print(f"wrote {args.output}")
    print(
        "nodes={nodes}, edges={edges}, commodities={commodities}, total_demand={demand:.1f}".format(
            nodes=int(instance["num_nodes"]),
            edges=instance["edge_src"].shape[0],
            commodities=instance["commodity_src"].shape[0],
            demand=float(instance["commodity_demand"].sum()),
        )
    )


if __name__ == "__main__":
    main()

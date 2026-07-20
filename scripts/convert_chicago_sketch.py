#!/usr/bin/env python3
"""Convert the TNTP Chicago-Sketch network into the PDHG MCNF npz format."""

import argparse
import json
import re
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = REPO_ROOT.parent / "TNTP" / "Chicago-Sketch"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "chicago_sketch_mcnf.npz"
DEFAULT_DISTANCE_FACTOR = 0.04
DEFAULT_TOLL_FACTOR = 0.02

NETWORK_COLUMNS = [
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
ORIGIN_RE = re.compile(r"^\s*Origin\s+([0-9]+)\b", re.IGNORECASE)
DEMAND_RE = re.compile(
    r"([0-9]+)\s*:\s*([-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?)\s*;"
)


def _parse_metadata_int(line):
    match = re.search(r">\s*([0-9]+)", line)
    return int(match.group(1)) if match else None


def _parse_metadata_float(line):
    match = re.search(
        r">\s*([-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?)",
        line,
    )
    return float(match.group(1)) if match else None


def _compute_cost(row, cost_field, distance_factor, toll_factor):
    if cost_field == "generalized_cost":
        return (
            float(row["free_flow_time"])
            + float(distance_factor) * float(row["length"])
            + float(toll_factor) * float(row["toll"])
        )
    return float(row[cost_field])


def read_chicago_sketch_net(path, cost_field, distance_factor, toll_factor):
    edges = []
    num_zones = None
    num_nodes = None
    first_thru_node = None
    num_links = None
    in_data = False

    with Path(path).open() as fp:
        for raw_line in fp:
            line = raw_line.strip()
            if not line:
                continue

            line_upper = line.upper()
            if line_upper.startswith("<NUMBER OF ZONES>"):
                num_zones = _parse_metadata_int(line)
                continue
            if line_upper.startswith("<NUMBER OF NODES>"):
                num_nodes = _parse_metadata_int(line)
                continue
            if line_upper.startswith("<FIRST THRU NODE>"):
                first_thru_node = _parse_metadata_int(line)
                continue
            if line_upper.startswith("<NUMBER OF LINKS>"):
                num_links = _parse_metadata_int(line)
                continue
            if line_upper.startswith("<END OF METADATA>"):
                in_data = True
                continue
            if not in_data or line.startswith("~"):
                continue

            record_text = line.split(";", 1)[0].strip()
            if not record_text:
                continue
            parts = record_text.split()
            if len(parts) < len(NETWORK_COLUMNS):
                raise ValueError(f"invalid network row in {path}: {raw_line!r}")

            row = dict(zip(NETWORK_COLUMNS, parts))
            src = int(row["init_node"]) - 1
            dst = int(row["term_node"]) - 1
            generalized_cost = _compute_cost(
                row,
                cost_field="generalized_cost",
                distance_factor=distance_factor,
                toll_factor=toll_factor,
            )
            edges.append(
                {
                    "src": src,
                    "dst": dst,
                    "capacity": float(row["capacity"]),
                    "length": float(row["length"]),
                    "free_flow_time": float(row["free_flow_time"]),
                    "b": float(row["b"]),
                    "power": float(row["power"]),
                    "speed": float(row["speed"]),
                    "toll": float(row["toll"]),
                    "link_type": int(row["link_type"]),
                    "generalized_cost": generalized_cost,
                    "cost": _compute_cost(
                        row,
                        cost_field=cost_field,
                        distance_factor=distance_factor,
                        toll_factor=toll_factor,
                    ),
                }
            )

    if not edges:
        raise ValueError(f"no edges found in {path}")
    if num_nodes is None:
        num_nodes = max(max(edge["src"], edge["dst"]) for edge in edges) + 1
    if num_links is not None and num_links != len(edges):
        raise ValueError(
            f"{path} declares {num_links} links, but {len(edges)} rows were parsed"
        )

    return {
        "num_zones": num_zones,
        "num_nodes": num_nodes,
        "first_thru_node": first_thru_node,
        "num_links": num_links,
        "edges": edges,
    }


def read_chicago_sketch_trips(path):
    commodities = []
    num_zones = None
    total_od_flow = None
    current_origin = None
    parsed_total_od_flow = 0.0
    skipped_self_demand = 0.0
    skipped_zero_demand = 0.0
    in_data = False

    with Path(path).open() as fp:
        for raw_line in fp:
            line = raw_line.strip()
            if not line:
                continue

            line_upper = line.upper()
            if line_upper.startswith("<NUMBER OF ZONES>"):
                num_zones = _parse_metadata_int(line)
                continue
            if line_upper.startswith("<TOTAL OD FLOW>"):
                total_od_flow = _parse_metadata_float(line)
                continue
            if line_upper.startswith("<END OF METADATA>"):
                in_data = True
                continue
            if not in_data or line.startswith("~"):
                continue

            origin_match = ORIGIN_RE.match(line)
            if origin_match:
                current_origin = int(origin_match.group(1)) - 1
                if current_origin < 0:
                    raise ValueError(f"invalid origin in {path}: {raw_line!r}")

            demand_matches = list(DEMAND_RE.finditer(line))
            if not demand_matches:
                if origin_match:
                    continue
                raise ValueError(f"invalid trip row in {path}: {raw_line!r}")
            if current_origin is None:
                raise ValueError(f"trip demand appears before an origin in {path}")

            for match in demand_matches:
                dst = int(match.group(1)) - 1
                demand = float(match.group(2))
                if demand <= 0.0:
                    skipped_zero_demand += demand
                    continue

                parsed_total_od_flow += demand
                if current_origin == dst:
                    skipped_self_demand += demand
                    continue
                commodities.append((current_origin, dst, demand))

    if not commodities:
        raise ValueError(f"no positive OD demands found in {path}")

    if num_zones is not None:
        for src, dst, _ in commodities:
            if src >= num_zones or dst >= num_zones:
                raise ValueError("OD node id exceeds number of zones")

    if total_od_flow is not None and not np.isclose(
        parsed_total_od_flow, total_od_flow, rtol=1e-9, atol=1e-4
    ):
        raise ValueError(
            f"{path} declares total OD flow {total_od_flow}, "
            f"but parsed positive demand sums to {parsed_total_od_flow}"
        )

    return {
        "num_zones": num_zones,
        "total_od_flow": total_od_flow,
        "parsed_total_od_flow": parsed_total_od_flow,
        "skipped_self_demand": skipped_self_demand,
        "skipped_zero_demand": skipped_zero_demand,
        "commodities": commodities,
    }


def build_instance(
    network,
    trips,
    cost_field,
    capacity_scale,
    demand_scale,
    distance_factor,
    toll_factor,
):
    num_nodes = network["num_nodes"]
    edges = network["edges"]
    commodities = trips["commodities"]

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
    edge_b = np.array([edge["b"] for edge in edges], dtype=np.float64)
    edge_power = np.array([edge["power"] for edge in edges], dtype=np.float64)
    edge_speed = np.array([edge["speed"] for edge in edges], dtype=np.float64)
    edge_toll = np.array([edge["toll"] for edge in edges], dtype=np.float64)
    edge_link_type = np.array([edge["link_type"] for edge in edges], dtype=np.int64)
    edge_generalized_cost = np.array(
        [edge["generalized_cost"] for edge in edges], dtype=np.float64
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
    nonpositive_costs = np.flatnonzero(edge_cost <= 0.0)
    if nonpositive_costs.shape[0] > 0:
        raise ValueError(
            f"edge costs must be positive for adjacency; cost_field={cost_field!r} "
            f"has {nonpositive_costs.shape[0]} nonpositive values"
        )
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

    unscaled_total_demand = sum(item[2] for item in commodities)
    metadata = {
        "dataset": "Chicago-Sketch",
        "source": "TNTP Chicago-Sketch",
        "cost_field": cost_field,
        "cost_formula": "free_flow_time + distance_factor * length + toll_factor * toll",
        "distance_factor": float(distance_factor),
        "toll_factor": float(toll_factor),
        "node_index_base": 0,
        "capacity_scale": float(capacity_scale),
        "demand_scale": float(demand_scale),
        "num_zones": (
            int(network["num_zones"]) if network["num_zones"] is not None else None
        ),
        "first_thru_node": (
            int(network["first_thru_node"])
            if network["first_thru_node"] is not None
            else None
        ),
        "num_nodes": int(num_nodes),
        "num_edges": int(num_edges),
        "num_commodities": int(commodity_src.shape[0]),
        "declared_total_od_flow": trips["total_od_flow"],
        "parsed_total_od_flow": float(trips["parsed_total_od_flow"]),
        "skipped_self_demand": float(trips["skipped_self_demand"]),
        "skipped_zero_demand": float(trips["skipped_zero_demand"]),
        "unscaled_total_demand": float(unscaled_total_demand),
        "total_demand": float(commodity_demand.sum()),
    }

    return {
        "schema_version": np.array(1, dtype=np.int64),
        "dataset_name": np.array("Chicago-Sketch"),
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
        "edge_generalized_cost": edge_generalized_cost,
        "edge_b": edge_b,
        "edge_power": edge_power,
        "edge_speed": edge_speed,
        "edge_toll": edge_toll,
        "edge_link_type": edge_link_type,
        "commodity_src": commodity_src,
        "commodity_dst": commodity_dst,
        "commodity_demand": commodity_demand,
        "commodity_weight": np.ones(commodity_src.shape[0], dtype=np.float64),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert TNTP Chicago-Sketch data to the PDHG MCNF npz format.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--net-file", type=Path, default=None)
    parser.add_argument("--trips-file", type=Path, default=None)
    parser.add_argument(
        "--cost-field",
        choices=("generalized_cost", "free_flow_time", "length"),
        default="generalized_cost",
        help="network field used as the linear edge cost p",
    )
    parser.add_argument(
        "--distance-factor",
        type=float,
        default=DEFAULT_DISTANCE_FACTOR,
        help="minutes per mile used in the generalized cost formula",
    )
    parser.add_argument(
        "--toll-factor",
        type=float,
        default=DEFAULT_TOLL_FACTOR,
        help="minutes per cent used in the generalized cost formula",
    )
    parser.add_argument("--capacity-scale", type=float, default=1.0)
    parser.add_argument("--demand-scale", type=float, default=1.0)
    return parser.parse_args()


def main():
    args = parse_args()
    net_file = args.net_file or args.input_dir / "ChicagoSketch_net.tntp"
    trips_file = args.trips_file or args.input_dir / "ChicagoSketch_trips.tntp"

    network = read_chicago_sketch_net(
        net_file,
        cost_field=args.cost_field,
        distance_factor=args.distance_factor,
        toll_factor=args.toll_factor,
    )
    trips = read_chicago_sketch_trips(trips_file)
    if (
        network["num_zones"] is not None
        and trips["num_zones"] is not None
        and network["num_zones"] != trips["num_zones"]
    ):
        raise ValueError(
            f"network declares {network['num_zones']} zones, "
            f"but trips declare {trips['num_zones']}"
        )

    instance = build_instance(
        network=network,
        trips=trips,
        cost_field=args.cost_field,
        capacity_scale=args.capacity_scale,
        demand_scale=args.demand_scale,
        distance_factor=args.distance_factor,
        toll_factor=args.toll_factor,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **instance)
    print(f"wrote {args.output}")
    print(
        "nodes={nodes}, edges={edges}, commodities={commodities}, total_demand={demand:.2f}, skipped_self_demand={self_demand:.2f}".format(
            nodes=int(instance["num_nodes"]),
            edges=instance["edge_src"].shape[0],
            commodities=instance["commodity_src"].shape[0],
            demand=float(instance["commodity_demand"].sum()),
            self_demand=float(trips["skipped_self_demand"]),
        )
    )


if __name__ == "__main__":
    main()

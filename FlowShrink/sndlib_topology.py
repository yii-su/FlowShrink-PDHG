"""Topology-only SNDlib instance generation for MCNF experiments."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import utils


NODE_RE = re.compile(
    r"^(?P<node>\S+)(?:\s*\(\s*(?P<x>[-+0-9.eE]+)\s+(?P<y>[-+0-9.eE]+)\s*\))?"
)
LINK_RE = re.compile(r"^(?P<link>\S+)\s*\(\s*(?P<src>\S+)\s+(?P<dst>\S+)\s*\)")


@dataclass(frozen=True)
class SNDlibTopology:
    name: str
    node_ids: tuple[str, ...]
    node_coordinates: np.ndarray
    links: tuple[tuple[str, str, str], ...]


def _default_topology_name(path: Path) -> str:
    stem = path.stem
    if stem.startswith("sndlib-"):
        return stem.removeprefix("sndlib-")
    return stem


def read_sndlib_topology(path):
    """Read only NODES and LINKS from an SNDlib native-format file."""
    path = Path(path)
    node_ids = []
    node_coordinates = []
    links = []
    section = None
    topology_name = _default_topology_name(path)

    with path.open() as fp:
        for raw_line in fp:
            line = raw_line.strip()
            name_match = re.match(r"#\s*network\s+(?P<name>\S+)", line)
            if name_match:
                topology_name = name_match.group("name")

            if not line or line.startswith("#") or line.startswith("?"):
                continue
            if line.startswith("NODES"):
                section = "nodes"
                continue
            if line.startswith("LINKS"):
                section = "links"
                continue
            if line.startswith("DEMANDS") or line.startswith("ADMISSIBLE_PATHS"):
                section = None
                continue
            if line == ")":
                section = None
                continue

            if section == "nodes":
                match = NODE_RE.match(line)
                if not match:
                    raise ValueError(f"invalid SNDlib node row in {path}: {raw_line!r}")
                node_ids.append(match.group("node"))
                if match.group("x") is None:
                    node_coordinates.append((np.nan, np.nan))
                else:
                    node_coordinates.append(
                        (float(match.group("x")), float(match.group("y")))
                    )
            elif section == "links":
                match = LINK_RE.match(line)
                if not match:
                    raise ValueError(f"invalid SNDlib link row in {path}: {raw_line!r}")
                links.append(
                    (match.group("link"), match.group("src"), match.group("dst"))
                )

    if not node_ids:
        raise ValueError(f"no SNDlib nodes found in {path}")
    if not links:
        raise ValueError(f"no SNDlib links found in {path}")
    if len(set(node_ids)) != len(node_ids):
        raise ValueError(f"duplicate SNDlib node id in {path}")

    node_set = set(node_ids)
    bad_links = [
        (link_id, src, dst)
        for link_id, src, dst in links
        if src not in node_set or dst not in node_set
    ]
    if bad_links:
        raise ValueError(f"links reference unknown nodes in {path}: {bad_links[:3]}")

    return SNDlibTopology(
        name=topology_name,
        node_ids=tuple(node_ids),
        node_coordinates=np.asarray(node_coordinates, dtype=np.float64),
        links=tuple(links),
    )


def _build_bidirected_edges(topology, edge_cost):
    node_index = {node_id: idx for idx, node_id in enumerate(topology.node_ids)}
    edge_src = []
    edge_dst = []
    physical_link_id = []
    edge_direction = []
    seen = set()

    for link_idx, (link_id, src_name, dst_name) in enumerate(topology.links):
        src = node_index[src_name]
        dst = node_index[dst_name]
        if src == dst:
            raise ValueError(f"self-loop link is not supported: {link_id}")

        for direction, u, v in (("forward", src, dst), ("reverse", dst, src)):
            if (u, v) in seen:
                continue
            seen.add((u, v))
            edge_src.append(u)
            edge_dst.append(v)
            physical_link_id.append(link_id)
            edge_direction.append(direction)

    if len(edge_src) != len(edge_cost):
        raise ValueError("edge_cost length must match bidirected edge count")

    return (
        np.asarray(edge_src, dtype=np.int64),
        np.asarray(edge_dst, dtype=np.int64),
        np.asarray(physical_link_id),
        np.asarray(edge_direction),
    )


def _generate_bidirected_costs(topology, cost_min, cost_max, seed):
    if cost_min <= 0.0 or cost_max <= 0.0 or cost_min >= cost_max:
        raise ValueError("cost range must satisfy 0 < cost_min < cost_max")

    rng = np.random.default_rng(seed)
    physical_cost = np.exp(
        rng.random(len(topology.links)) * (np.log(cost_max) - np.log(cost_min))
        + np.log(cost_min)
    )
    edge_cost = np.repeat(physical_cost, 2)
    return edge_cost.astype(np.float64)


def _build_adjacency(num_nodes, edge_src, edge_dst, edge_cost):
    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    for idx, (src, dst, cost) in enumerate(zip(edge_src, edge_dst, edge_cost)):
        if adjacency[src, dst] != 0.0:
            raise ValueError(f"duplicate directed edge {src}->{dst} at {idx}")
        adjacency[src, dst] = cost
    return adjacency


def _build_incidence(num_nodes, edge_src, edge_dst):
    num_edges = edge_src.shape[0]
    A_inc = np.zeros((num_nodes, num_edges), dtype=np.float64)
    edge_idx = np.arange(num_edges)
    A_inc[edge_src, edge_idx] = -1.0
    A_inc[edge_dst, edge_idx] = 1.0
    return A_inc


def _reachable_ordered_pairs(adjacency):
    pairs = []
    for src in range(adjacency.shape[0]):
        reachable = utils.bfs_reachable(adjacency, src)
        for dst in reachable:
            if dst != src:
                pairs.append((src, dst))
    return pairs


def generate_topology_commodities(
    adjacency,
    num_commodities=None,
    max_demand=10.0,
    seed=1,
):
    """Generate OD pairs and demands from topology under a fixed protocol."""
    if max_demand <= 1.0:
        raise ValueError("max_demand must be greater than 1.0")

    pairs = _reachable_ordered_pairs(adjacency)
    if not pairs:
        raise ValueError("topology has no reachable source-destination pairs")

    rng = np.random.default_rng(seed)
    if num_commodities is None:
        selected_indices = np.arange(len(pairs))
    else:
        if num_commodities <= 0:
            raise ValueError("num_commodities must be positive")
        replace = num_commodities > len(pairs)
        selected_indices = rng.choice(len(pairs), size=num_commodities, replace=replace)

    selected_pairs = [pairs[int(idx)] for idx in selected_indices]
    commodity_src = np.asarray([src for src, _ in selected_pairs], dtype=np.int64)
    commodity_dst = np.asarray([dst for _, dst in selected_pairs], dtype=np.int64)
    commodity_demand = rng.uniform(1.0, max_demand, size=len(selected_pairs)).astype(
        np.float64
    )
    return commodity_src, commodity_dst, commodity_demand


def create_sndlib_mcnf_instance(
    path,
    num_commodities=None,
    seed=1,
    max_demand=10.0,
    cost_min=0.5,
    cost_max=5.0,
    capacity_factor_min=1.0,
    capacity_factor_max=5.0,
    capacity_strategy="uniform",
):
    """Create solver-ready MCNF arrays from SNDlib topology only.

    The SNDlib native demand, capacity, and cost fields are intentionally ignored.
    Only the node set and link endpoint pairs define the real-world topology.
    """
    topology = read_sndlib_topology(path)
    edge_cost = _generate_bidirected_costs(topology, cost_min, cost_max, seed)
    edge_src, edge_dst, physical_link_id, edge_direction = _build_bidirected_edges(
        topology, edge_cost
    )

    num_nodes = len(topology.node_ids)
    adjacency = _build_adjacency(num_nodes, edge_src, edge_dst, edge_cost)
    A_inc = _build_incidence(num_nodes, edge_src, edge_dst)
    commodity_src, commodity_dst, commodity_demand = generate_topology_commodities(
        adjacency,
        num_commodities=num_commodities,
        max_demand=max_demand,
        seed=seed,
    )
    commodities = [
        (int(src), int(dst), float(demand))
        for src, dst, demand in zip(commodity_src, commodity_dst, commodity_demand)
    ]
    edge_capacity = utils.generate_capacity_constraints(
        A_inc,
        commodities,
        capacity_factor_min,
        capacity_factor_max,
        strategy=capacity_strategy,
        seed=seed,
    ).astype(np.float64)
    commodity_weight = utils.generate_weight(
        len(commodities), dimtype="vector", seed=seed
    ).astype(np.float64)

    commodity_policy = "all_reachable_ordered_pairs"
    if num_commodities is not None:
        commodity_policy = "sampled_reachable_ordered_pairs"

    metadata = {
        "capacity_distribution": (
            f"FlowShrink.utils.generate_capacity_constraints("
            f"strategy={capacity_strategy}, factor_min={capacity_factor_min}, "
            f"factor_max={capacity_factor_max})"
        ),
        "commodity_policy": commodity_policy,
        "cost_distribution": f"log_uniform[{cost_min}, {cost_max}] per physical link",
        "dataset": topology.name,
        "demand_distribution": f"uniform[1.0, {max_demand}]",
        "generation_protocol": "sndlib_topology_only_v1",
        "ignored_native_fields": [
            "DEMANDS",
            "pre_installed_capacity",
            "pre_installed_capacity_cost",
            "routing_cost",
            "setup_cost",
            "module_capacity",
            "module_cost",
        ],
        "link_direction_policy": "bidirected arcs; reverse arc shares physical-link cost",
        "num_commodities": int(len(commodities)),
        "num_directed_edges": int(edge_src.shape[0]),
        "num_nodes": int(num_nodes),
        "num_physical_links": int(len(topology.links)),
        "seed": int(seed),
        "source": f"SNDlib native topology: {Path(path)}",
        "weight_distribution": "FlowShrink.utils.generate_weight(vector)",
    }

    return {
        "schema_version": np.array(2, dtype=np.int64),
        "dataset_name": np.array(f"sndlib-{topology.name}"),
        "metadata_json": np.array(json.dumps(metadata, sort_keys=True)),
        "num_nodes": np.array(num_nodes, dtype=np.int64),
        "node_ids": np.asarray(topology.node_ids),
        "node_coordinates": topology.node_coordinates,
        "adjacency": adjacency,
        "A_inc": A_inc,
        "edge_id": np.arange(edge_src.shape[0], dtype=np.int64),
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_cost": edge_cost,
        "edge_capacity": edge_capacity,
        "physical_link_id": physical_link_id,
        "edge_direction": edge_direction,
        "commodity_src": commodity_src,
        "commodity_dst": commodity_dst,
        "commodity_demand": commodity_demand,
        "commodity_weight": commodity_weight,
    }


def save_sndlib_mcnf_instance(output_path, instance):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **instance)
    return output_path

#!/usr/bin/env python3
"""Collect SNDlib formal experiment logs into CSV and TeX outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from FlowShrink import sndlib_topology
from FlowShrink import utils


FLOAT_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"

BEGIN_PDHG_RE = re.compile(
    r"^=+ BEGIN sndlib_pdhg_formal "
    r"case=(?P<case>\S+) path=(?P<path>\S+) commodities=(?P<commodities>\d+) "
    r"seed=(?P<seed>\d+) start_type=(?P<start_type>\S+) batches=(?P<batches>\d+) "
    r"phase=(?P<phase>\S+) round=(?P<round>\S+)"
)
END_PDHG_RE = re.compile(r"^=+ END sndlib_pdhg_formal .* status=(?P<status>\d+)")
BEGIN_MPAX_RE = re.compile(
    r"^=+ BEGIN sndlib_mpax_formal "
    r"case=(?P<case>\S+) path=(?P<path>\S+) commodities=(?P<commodities>\d+) "
    r"seed=(?P<seed>\d+) phase=(?P<phase>\S+) round=(?P<round>\S+)"
)
END_MPAX_RE = re.compile(r"^=+ END sndlib_mpax_formal .* status=(?P<status>\d+)")
BEGIN_REF_RE = re.compile(
    r"^=+ BEGIN sndlib_reference_formal "
    r"case=(?P<case>\S+) path=(?P<path>\S+) commodities=(?P<commodities>\d+) "
    r"seed=(?P<seed>\d+)"
)
END_REF_RE = re.compile(r"^=+ END sndlib_reference_formal .* status=(?P<status>\d+)")

INIT_RE = re.compile(r":\s*[-+0-9.eE]+\s*ms\s*\((?P<seconds>[-+0-9.eE]+)\s*s\)")
LOOP_RE = re.compile(r"PDHG total time:\s*(?P<seconds>[-+0-9.eE]+)\s*s")
RUN_TOTAL_RE = re.compile(r"RUN_TOTAL_TIME_SEC:\s*(?P<seconds>[-+0-9.eE]+)")
REFERENCE_TOTAL_RE = re.compile(r"REFERENCE_TOTAL_TIME_SEC:\s*(?P<seconds>[-+0-9.eE]+)")
PDHG_OBJECTIVE_RE = re.compile(r"PDHG objective:\s*(?P<tail>.+)")
MPAX_OBJECTIVE_RE = re.compile(r"MPAX objective:\s*(?P<tail>.+)")
GUROBI_OBJECTIVE_RE = re.compile(r"Gurobi objective:\s*(?P<objective>[-+0-9.eE]+)")
GUROBI_RECOMPUTED_RE = re.compile(
    r"Gurobi recomputed objective:\s*(?P<objective>[-+0-9.eE]+)"
)
GUROBI_STATUS_RE = re.compile(r"Gurobi status:\s*(?P<status>\S+)")
GUROBI_ERROR_RE = re.compile(
    r"(?P<error>(?:gurobipy\._exception\.)?GurobiError: .+|ModuleNotFoundError: .+|Could not resolve host: .+)"
)
MPAX_SOLVER_TIME_RE = re.compile(
    r"(?:MPAX|raPDHG|solver).*?(?:total|solve|runtime).*?time.*?:\s*"
    rf"(?P<seconds>{FLOAT_PATTERN})\s*s",
    re.IGNORECASE,
)
MPAX_TIMING_RE = re.compile(
    rf"-\s*(?P<name>Preconditioning|Iteration loop|Feasibility polishing):\s*"
    rf"(?P<seconds>{FLOAT_PATTERN})\s*seconds",
    re.IGNORECASE,
)
MPAX_TERMINATED_RE = re.compile(
    r"Terminated after\s+(?P<iter>\d+)\s+iterations\.\s+Termination Status:\s*(?P<status>\S+)",
    re.IGNORECASE,
)
CONVERGED_RE = re.compile(r"Converged at iter\s+(?P<iter>\d+)")
MAX_ITER_RE = re.compile(r"Max iterations reached")
ITER_RE = re.compile(
    r"Iter\s+(?P<iter>\d+)\s+\|\s+r_p=(?P<r_p>[-+0-9.eE]+)\s+\|\s+"
    r"r_d=(?P<r_d>[-+0-9.eE]+)\s+\|\s+r_p_rel=(?P<r_p_rel>[-+0-9.eE]+)\s+\|\s+"
    r"r_d_rel=(?P<r_d_rel>[-+0-9.eE]+)"
)
MPAX_ITER_RE = re.compile(
    r"\b(?:iter|iteration|iterations|num_iterations)\b[^0-9]*(?P<iter>\d+)",
    re.IGNORECASE,
)

EXPECTED_IGNORED_NATIVE_FIELDS = {
    "DEMANDS",
    "pre_installed_capacity",
    "pre_installed_capacity_cost",
    "routing_cost",
    "setup_cost",
    "module_capacity",
    "module_cost",
}


@dataclass(frozen=True)
class CaseSpec:
    name: str
    path: Path
    commodities: int


def parse_case_spec(spec: str) -> CaseSpec:
    parts = spec.split(":", 2)
    if len(parts) != 3:
        raise ValueError(f"invalid case spec {spec!r}; expected case:path:commodities")
    name, path_str, commodities_str = parts
    return CaseSpec(name=name, path=Path(path_str), commodities=int(commodities_str))


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def first_float(text: str) -> float | None:
    match = re.search(FLOAT_PATTERN, text)
    if not match:
        return None
    return parse_float(match.group(0))


def median_or_empty(values: list[object]) -> float | str:
    clean = [float(value) for value in values if isinstance(value, (int, float))]
    clean = [value for value in clean if math.isfinite(value)]
    if not clean:
        return ""
    return statistics.median(clean)


def metadata_dict(instance: dict[str, object]) -> dict[str, object]:
    raw = instance["metadata_json"]
    if hasattr(raw, "item"):
        raw = raw.item()
    return json.loads(str(raw))


def validate_case(spec: CaseSpec, seed: int) -> dict[str, object]:
    try:
        instance_a = sndlib_topology.create_sndlib_mcnf_instance(
            spec.path, num_commodities=spec.commodities, seed=seed
        )
        instance_b = sndlib_topology.create_sndlib_mcnf_instance(
            spec.path, num_commodities=spec.commodities, seed=seed
        )
        topology = sndlib_topology.read_sndlib_topology(spec.path)
        metadata = metadata_dict(instance_a)
    except Exception as exc:  # surfaced in protocol_validation.csv
        return {
            "case": spec.name,
            "path": str(spec.path),
            "seed": seed,
            "commodities": spec.commodities,
            "status": "fail",
            "message": f"{type(exc).__name__}: {exc}",
        }

    adjacency = np.asarray(instance_a["adjacency"])
    edge_src = np.asarray(instance_a["edge_src"], dtype=np.int64)
    edge_dst = np.asarray(instance_a["edge_dst"], dtype=np.int64)
    edge_cost = np.asarray(instance_a["edge_cost"], dtype=np.float64)
    edge_capacity = np.asarray(instance_a["edge_capacity"], dtype=np.float64)
    commodity_src = np.asarray(instance_a["commodity_src"], dtype=np.int64)
    commodity_dst = np.asarray(instance_a["commodity_dst"], dtype=np.int64)
    commodity_demand = np.asarray(instance_a["commodity_demand"], dtype=np.float64)
    commodity_weight = np.asarray(instance_a["commodity_weight"], dtype=np.float64)

    expected_nodes = len(topology.node_ids)
    expected_physical_links = len(topology.links)
    expected_directed_edges = expected_physical_links * 2

    repeatable = all(
        np.array_equal(np.asarray(instance_a[key]), np.asarray(instance_b[key]))
        for key in (
            "edge_src",
            "edge_dst",
            "edge_cost",
            "edge_capacity",
            "commodity_src",
            "commodity_dst",
            "commodity_demand",
            "commodity_weight",
        )
    )

    node_count_ok = int(instance_a["num_nodes"]) == expected_nodes
    directed_edges_ok = edge_src.shape[0] == expected_directed_edges
    lengths_ok = (
        edge_src.shape[0]
        == edge_dst.shape[0]
        == edge_cost.shape[0]
        == edge_capacity.shape[0]
        == expected_directed_edges
    )
    commodity_lengths_ok = (
        commodity_src.shape[0]
        == commodity_dst.shape[0]
        == commodity_demand.shape[0]
        == commodity_weight.shape[0]
        == spec.commodities
    )
    node_range_ok = (
        np.all(edge_src >= 0)
        and np.all(edge_dst >= 0)
        and np.all(edge_src < expected_nodes)
        and np.all(edge_dst < expected_nodes)
        and np.all(commodity_src >= 0)
        and np.all(commodity_dst >= 0)
        and np.all(commodity_src < expected_nodes)
        and np.all(commodity_dst < expected_nodes)
    )
    positivity_ok = (
        np.all(edge_cost > 0.0)
        and np.all(edge_capacity > 0.0)
        and np.all(commodity_demand > 0.0)
        and np.all(commodity_weight > 0.0)
    )
    no_self_loops = np.all(edge_src != edge_dst) and np.all(commodity_src != commodity_dst)

    reachable_ok = True
    for src, dst in zip(commodity_src.tolist(), commodity_dst.tolist()):
        reachable = utils.bfs_reachable(adjacency, int(src))
        if int(dst) not in reachable:
            reachable_ok = False
            break

    edge_pairs: dict[tuple[int, int], float] = {}
    for src, dst, cost in zip(edge_src.tolist(), edge_dst.tolist(), edge_cost.tolist()):
        edge_pairs[(src, dst)] = cost
    shared_reverse_cost_ok = True
    for src, dst, cost in zip(edge_src.tolist(), edge_dst.tolist(), edge_cost.tolist()):
        reverse = edge_pairs.get((dst, src))
        if reverse is None or not math.isclose(cost, reverse, rel_tol=0.0, abs_tol=0.0):
            shared_reverse_cost_ok = False
            break

    generation_protocol_ok = metadata.get("generation_protocol") == "sndlib_topology_only_v1"
    metadata_sizes_ok = (
        metadata.get("num_nodes") == expected_nodes
        and metadata.get("num_physical_links") == expected_physical_links
        and metadata.get("num_directed_edges") == expected_directed_edges
    )
    ignored_fields_ok = EXPECTED_IGNORED_NATIVE_FIELDS.issubset(
        set(metadata.get("ignored_native_fields", []))
    )

    checks = {
        "generation_protocol_ok": generation_protocol_ok,
        "metadata_sizes_ok": metadata_sizes_ok,
        "ignored_fields_ok": ignored_fields_ok,
        "node_count_ok": node_count_ok,
        "directed_edges_ok": directed_edges_ok,
        "lengths_ok": lengths_ok,
        "commodity_lengths_ok": commodity_lengths_ok,
        "node_range_ok": node_range_ok,
        "positivity_ok": positivity_ok,
        "no_self_loops": no_self_loops,
        "reachable_ok": reachable_ok,
        "shared_reverse_cost_ok": shared_reverse_cost_ok,
        "repeatable": repeatable,
    }
    status = "pass" if all(checks.values()) else "fail"
    message = "" if status == "pass" else ", ".join(name for name, ok in checks.items() if not ok)

    return {
        "case": spec.name,
        "path": str(spec.path),
        "seed": seed,
        "commodities": spec.commodities,
        "num_nodes": expected_nodes,
        "num_physical_links": expected_physical_links,
        "num_directed_edges": expected_directed_edges,
        "generation_protocol": metadata.get("generation_protocol", ""),
        "status": status,
        "message": message,
        **checks,
    }


def collect_protocol_validation(
    case_specs: list[CaseSpec], seeds: list[int]
) -> list[dict[str, object]]:
    return [validate_case(spec, seed) for seed in seeds for spec in case_specs]


def parse_pdhg_logs(input_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for log_path in sorted(input_dir.glob("pdhg-*.txt")):
        current: dict[str, object] | None = None
        init_time_s: float | None = None
        last_iter: int | None = None

        for raw_line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            begin_match = BEGIN_PDHG_RE.match(raw_line)
            if begin_match:
                data = begin_match.groupdict()
                current = {
                    "solver": "pdhg",
                    "case": data["case"],
                    "path": data["path"],
                    "commodities": int(data["commodities"]),
                    "seed": int(data["seed"]),
                    "start_type": data["start_type"],
                    "batches": int(data["batches"]),
                    "phase": data["phase"],
                    "round": data["round"],
                    "log_file": log_path.name,
                    "converged": False,
                    "max_iterations_reached": False,
                }
                init_time_s = None
                last_iter = None
                continue

            if current is None:
                continue

            init_match = INIT_RE.search(raw_line)
            if init_match:
                init_time_s = parse_float(init_match.group("seconds"))
                current["init_time_s"] = init_time_s
                continue

            loop_match = LOOP_RE.search(raw_line)
            if loop_match:
                current["loop_time_s"] = parse_float(loop_match.group("seconds"))
                continue

            total_match = RUN_TOTAL_RE.search(raw_line)
            if total_match:
                current["process_total_time_s"] = parse_float(total_match.group("seconds"))
                continue

            objective_match = PDHG_OBJECTIVE_RE.search(raw_line)
            if objective_match:
                current["objective"] = first_float(objective_match.group("tail"))
                continue

            converged_match = CONVERGED_RE.search(raw_line)
            if converged_match:
                current["converged"] = True
                current["iteration_count"] = int(converged_match.group("iter"))
                continue

            if MAX_ITER_RE.search(raw_line):
                current["max_iterations_reached"] = True
                if last_iter is not None:
                    current["iteration_count"] = last_iter
                continue

            iter_match = ITER_RE.search(raw_line)
            if iter_match:
                last_iter = int(iter_match.group("iter"))
                current["iteration_count"] = last_iter
                continue

            end_match = END_PDHG_RE.match(raw_line)
            if end_match:
                current["exit_status"] = int(end_match.group("status"))
                if current.get("start_type") == "cold" and "init_time_s" not in current:
                    current["init_time_s"] = 0.0
                if "init_time_s" not in current and init_time_s is not None:
                    current["init_time_s"] = init_time_s
                loop_time = current.get("loop_time_s")
                init_value = current.get("init_time_s")
                if isinstance(loop_time, (int, float)) and isinstance(init_value, (int, float)):
                    current["algorithm_total_time_s"] = float(init_value) + float(loop_time)
                rows.append(current)
                current = None

    return rows


def parse_mpax_logs(input_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for log_path in sorted(input_dir.glob("mpax-*.txt")):
        current: dict[str, object] | None = None
        last_iter: int | None = None
        timing_total = 0.0

        for raw_line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            begin_match = BEGIN_MPAX_RE.match(raw_line)
            if begin_match:
                data = begin_match.groupdict()
                current = {
                    "solver": "mpax",
                    "case": data["case"],
                    "path": data["path"],
                    "commodities": int(data["commodities"]),
                    "seed": int(data["seed"]),
                    "start_type": "mpax",
                    "batches": 0,
                    "phase": data["phase"],
                    "round": data["round"],
                    "log_file": log_path.name,
                    "converged": "",
                    "max_iterations_reached": "",
                }
                last_iter = None
                timing_total = 0.0
                continue

            if current is None:
                continue

            objective_match = MPAX_OBJECTIVE_RE.search(raw_line)
            if objective_match:
                current["objective"] = first_float(objective_match.group("tail"))
                continue

            solver_time_match = MPAX_SOLVER_TIME_RE.search(raw_line)
            if solver_time_match:
                solver_time = parse_float(solver_time_match.group("seconds"))
                current["loop_time_s"] = solver_time
                current["algorithm_total_time_s"] = solver_time
                continue

            timing_match = MPAX_TIMING_RE.search(raw_line)
            if timing_match:
                seconds = parse_float(timing_match.group("seconds"))
                if seconds is not None:
                    timing_total += seconds
                    timing_name = timing_match.group("name").lower()
                    if timing_name == "preconditioning":
                        current["init_time_s"] = seconds
                    elif timing_name == "iteration loop":
                        current["loop_time_s"] = seconds
                    elif timing_name == "feasibility polishing":
                        current["mpax_feasibility_polishing_time_s"] = seconds
                continue

            total_match = RUN_TOTAL_RE.search(raw_line)
            if total_match:
                current["process_total_time_s"] = parse_float(total_match.group("seconds"))
                continue

            terminated_match = MPAX_TERMINATED_RE.search(raw_line)
            if terminated_match:
                last_iter = int(terminated_match.group("iter"))
                termination_status = terminated_match.group("status")
                current["iteration_count"] = last_iter
                current["termination_status"] = termination_status
                current["converged"] = termination_status == "2"
                current["max_iterations_reached"] = termination_status == "6"
                continue

            iter_match = MPAX_ITER_RE.search(raw_line)
            if iter_match:
                last_iter = int(iter_match.group("iter"))
                current["iteration_count"] = last_iter
                continue

            end_match = END_MPAX_RE.match(raw_line)
            if end_match:
                current["exit_status"] = int(end_match.group("status"))
                if "iteration_count" not in current and last_iter is not None:
                    current["iteration_count"] = last_iter
                if timing_total > 0.0:
                    current["algorithm_total_time_s"] = timing_total
                elif "algorithm_total_time_s" not in current:
                    current["algorithm_total_time_s"] = current.get("process_total_time_s", "")
                rows.append(current)
                current = None

    return rows


def parse_reference_logs(input_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for log_path in sorted(input_dir.glob("gurobi-formal-reference-*.txt")):
        current: dict[str, object] | None = None
        for raw_line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            begin_match = BEGIN_REF_RE.match(raw_line)
            if begin_match:
                data = begin_match.groupdict()
                current = {
                    "case": data["case"],
                    "path": data["path"],
                    "commodities": int(data["commodities"]),
                    "seed": int(data["seed"]),
                    "log_file": log_path.name,
                }
                continue

            if current is None:
                continue

            status_match = GUROBI_STATUS_RE.search(raw_line)
            if status_match:
                current["gurobi_status"] = status_match.group("status")
                continue

            objective_match = GUROBI_OBJECTIVE_RE.search(raw_line)
            if objective_match:
                current["gurobi_objective"] = parse_float(objective_match.group("objective"))
                continue

            recomputed_match = GUROBI_RECOMPUTED_RE.search(raw_line)
            if recomputed_match:
                current["gurobi_recomputed_objective"] = parse_float(
                    recomputed_match.group("objective")
                )
                continue

            total_match = REFERENCE_TOTAL_RE.search(raw_line)
            if total_match:
                current["reference_total_time_s"] = parse_float(total_match.group("seconds"))
                continue

            error_match = GUROBI_ERROR_RE.search(raw_line)
            if error_match:
                current["reference_error"] = error_match.group("error")
                continue

            end_match = END_REF_RE.match(raw_line)
            if end_match:
                current["exit_status"] = int(end_match.group("status"))
                rows.append(current)
                current = None

    return rows


def load_references(paths: list[Path]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in paths:
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                parsed = dict(row)
                parsed["source_csv"] = str(path)
                for key in ("commodities", "seed", "exit_status"):
                    if parsed.get(key) not in ("", None):
                        parsed[key] = int(parsed[key])
                for key in (
                    "gurobi_objective",
                    "gurobi_recomputed_objective",
                    "reference_total_time_s",
                ):
                    if parsed.get(key) not in ("", None):
                        parsed[key] = parse_float(str(parsed[key]))
                rows.append(parsed)
    return rows


def reference_objective(row: dict[str, object]) -> float | None:
    for key in ("gurobi_recomputed_objective", "gurobi_objective"):
        value = row.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
    return None


def make_summary(
    runs: list[dict[str, object]],
    references: list[dict[str, object]],
    case_specs: list[CaseSpec],
    seeds: list[int],
    measured_rounds: int,
    warm_batches: int,
) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, int, str, int], list[dict[str, object]]] = {}
    for run in runs:
        if run.get("phase") != "measured":
            continue
        key = (
            str(run["solver"]),
            str(run["case"]),
            int(run["seed"]),
            str(run["start_type"]),
            int(run["batches"]),
        )
        groups.setdefault(key, []).append(run)

    references_by_key = {
        (str(row.get("case")), int(row.get("seed", -1)), int(row.get("commodities", -1))): row
        for row in references
    }

    summary: list[dict[str, object]] = []
    solver_configs = (
        ("pdhg", "cold", 0),
        ("pdhg", "warm", warm_batches),
        ("mpax", "mpax", 0),
    )
    case_order = {spec.name: idx for idx, spec in enumerate(case_specs)}

    for seed in seeds:
        for spec in case_specs:
            topology = sndlib_topology.read_sndlib_topology(spec.path)
            reference = references_by_key.get((spec.name, seed, spec.commodities), {})
            ref_obj = reference_objective(reference)
            ref_status = reference.get("gurobi_status", "")
            if not ref_status and reference.get("exit_status") not in (None, "", 0):
                ref_status = "fail"

            for solver, start_type, batches in solver_configs:
                key = (solver, spec.name, seed, start_type, batches)
                group = groups.get(key, [])
                successful = [row for row in group if int(row.get("exit_status", 1)) == 0]
                round1_row = next(
                    (
                        row
                        for row in group
                        if str(row.get("round")) == "1" and int(row.get("exit_status", 1)) == 0
                    ),
                    None,
                )
                objective_round1 = round1_row.get("objective") if round1_row else ""

                normalized_suboptimality: float | str = ""
                if (
                    isinstance(objective_round1, (int, float))
                    and ref_obj is not None
                    and ref_obj != 0.0
                ):
                    normalized_suboptimality = abs(float(objective_round1) - ref_obj) / abs(ref_obj)

                summary.append(
                    {
                        "instance": spec.name,
                        "path": str(spec.path),
                        "nodes": len(topology.node_ids),
                        "directed_arcs": len(topology.links) * 2,
                        "commodities": spec.commodities,
                        "seed": seed,
                        "solver": solver,
                        "start_type": start_type,
                        "batches": batches,
                        "measured_rounds": measured_rounds,
                        "successful_rounds": len(successful),
                        "converged_rounds": sum(
                            int(bool(row.get("converged"))) for row in successful
                        ),
                        "init_time_s_median": median_or_empty(
                            [row.get("init_time_s") for row in successful]
                        ),
                        "loop_time_s_median": median_or_empty(
                            [row.get("loop_time_s") for row in successful]
                        ),
                        "algorithm_total_time_s_median": median_or_empty(
                            [row.get("algorithm_total_time_s") for row in successful]
                        ),
                        "process_total_time_s_median": median_or_empty(
                            [row.get("process_total_time_s") for row in successful]
                        ),
                        "iteration_count_median": median_or_empty(
                            [row.get("iteration_count") for row in successful]
                        ),
                        "objective_round1": objective_round1,
                        "reference_objective": ref_obj if ref_obj is not None else "",
                        "normalized_suboptimality": normalized_suboptimality,
                        "reference_status": ref_status,
                        "reference_seed": reference.get("seed", ""),
                        "log_file": group[0].get("log_file", "") if group else "",
                        "case_order": case_order[spec.name],
                    }
                )

    solver_order = {"pdhg": 0, "mpax": 1}
    start_order = {"cold": 0, "warm": 1, "mpax": 2}
    summary.sort(
        key=lambda row: (
            int(row["seed"]),
            int(row["case_order"]),
            solver_order.get(str(row["solver"]), 99),
            start_order.get(str(row["start_type"]), 99),
        )
    )
    for row in summary:
        row.pop("case_order", None)
    return summary


def as_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def fmt_fixed(value: object, digits: int) -> str:
    number = as_float(value)
    if number is None:
        return "TBD"
    return f"{number:.{digits}f}"


def fmt_int(value: object) -> str:
    number = as_float(value)
    if number is None:
        return "TBD"
    return f"{number:.0f}"


def fmt_ratio(numerator: object, denominator: object, scale: float = 1.0, digits: int = 2) -> str:
    num = as_float(numerator)
    den = as_float(denominator)
    if num is None or den is None or den == 0.0:
        return "TBD"
    return f"{(num / den) * scale:.{digits}f}"


def fmt_saved(cold_iter: object, warm_iter: object) -> str:
    cold = as_float(cold_iter)
    warm = as_float(warm_iter)
    if cold is None or warm is None or cold == 0.0:
        return "TBD"
    return f"{((cold - warm) / cold) * 100.0:.2f}"


def fmt_sci_tex(value: object) -> str:
    number = as_float(value)
    if number is None:
        return "TBD"
    if number == 0.0:
        return "0"
    exponent = math.floor(math.log10(abs(number)))
    mantissa = number / (10.0**exponent)
    return rf"${mantissa:.2f}\times10^{{{exponent}}}$"


def summary_index(summary: list[dict[str, object]]) -> dict[tuple[str, int, str, str], dict[str, object]]:
    return {
        (str(row["instance"]), int(row["seed"]), str(row["solver"]), str(row["start_type"])): row
        for row in summary
    }


def write_runtime_table(path: Path, seed: int, case_specs: list[CaseSpec], summary: list[dict[str, object]]) -> None:
    rows = summary_index(summary)
    lines = [
        r"\begin{table*}[htb]",
        r"\centering",
        rf"\caption{{Real-world SNDlib runtime and iteration comparison (seed=${seed}$).}}",
        rf"\label{{tab:real-world-speedup-loop-seed{seed}}}",
        r"\begin{tabular}{lrrr cccccc cc ccc}",
        r"\toprule",
        r"\multicolumn{4}{c}{problem sizes} & \multicolumn{6}{c}{timing (s)} & ",
        r"\multicolumn{2}{c}{speedups} & \multicolumn{3}{c}{iterations} \\",
        r"\cmidrule(lr){1-4} \cmidrule(lr){5-10} \cmidrule(lr){11-12} \cmidrule(lr){13-15}",
        r"instance & $|V|$ & $|E|$ & $K$ & init & loop & total & ratio(\%) & cold & MPAX & vs cold & vs MPAX & warm & cold & saved(\%) \\",
        r"\midrule",
    ]

    for spec in case_specs:
        warm = rows.get((spec.name, seed, "pdhg", "warm"), {})
        cold = rows.get((spec.name, seed, "pdhg", "cold"), {})
        mpax = rows.get((spec.name, seed, "mpax", "mpax"), {})
        warm_total = warm.get("algorithm_total_time_s_median", "")
        cold_total = cold.get("algorithm_total_time_s_median", "")
        mpax_total = mpax.get("algorithm_total_time_s_median", "")
        warm_iter = warm.get("iteration_count_median", "")
        cold_iter = cold.get("iteration_count_median", "")
        lines.append(
            " & ".join(
                [
                    spec.name,
                    str(warm.get("nodes") or cold.get("nodes") or mpax.get("nodes") or ""),
                    str(warm.get("directed_arcs") or cold.get("directed_arcs") or mpax.get("directed_arcs") or ""),
                    str(spec.commodities),
                    fmt_fixed(warm.get("init_time_s_median", ""), 3),
                    fmt_fixed(warm.get("loop_time_s_median", ""), 3),
                    fmt_fixed(warm_total, 2),
                    fmt_ratio(warm.get("init_time_s_median", ""), warm_total, scale=100.0, digits=2),
                    fmt_fixed(cold_total, 2),
                    fmt_fixed(mpax_total, 2),
                    fmt_ratio(cold_total, warm_total, digits=3),
                    fmt_ratio(mpax_total, warm_total, digits=3),
                    fmt_int(warm_iter),
                    fmt_int(cold_iter),
                    fmt_saved(cold_iter, warm_iter),
                ]
            )
            + r" \\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_precision_table(path: Path, case_specs: list[CaseSpec], summary: list[dict[str, object]]) -> None:
    lines = [
        r"\begin{table*}[htb]",
        r"\centering",
        r"\caption{Real-world SNDlib normalized suboptimality (worst case over referenced seeds).}",
        r"\label{tab:real-world-normalized-suboptimality}",
        r"\begin{tabular}{lrrr ccc}",
        r"\toprule",
        r"\multicolumn{4}{c}{real-world topology} & ",
        r"\multicolumn{3}{c}{normalized suboptimality (worst case)}\\",
        r"\cmidrule(lr){1-4} \cmidrule(lr){5-7}",
        r"instance & $|V|$ & $|E|$ & $K$ & warm PDHG & cold PDHG & MPAX\\",
        r"\midrule",
    ]
    for spec in case_specs:
        rows = [row for row in summary if row["instance"] == spec.name]
        nodes = rows[0].get("nodes", "") if rows else ""
        arcs = rows[0].get("directed_arcs", "") if rows else ""
        values = {}
        for solver, start_type, label in (
            ("pdhg", "warm", "warm"),
            ("pdhg", "cold", "cold"),
            ("mpax", "mpax", "mpax"),
        ):
            candidates = [
                as_float(row.get("normalized_suboptimality"))
                for row in rows
                if row.get("solver") == solver and row.get("start_type") == start_type
            ]
            candidates = [value for value in candidates if value is not None]
            values[label] = max(candidates) if candidates else ""
        lines.append(
            " & ".join(
                [
                    spec.name,
                    str(nodes),
                    str(arcs),
                    str(spec.commodities),
                    fmt_sci_tex(values["warm"]),
                    fmt_sci_tex(values["cold"]),
                    fmt_sci_tex(values["mpax"]),
                ]
            )
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_outputs(
    output_dir: Path,
    protocol_rows: list[dict[str, object]],
    runs: list[dict[str, object]],
    references: list[dict[str, object]],
    summary: list[dict[str, object]],
    case_specs: list[CaseSpec],
    seeds: list[int],
) -> None:
    protocol_columns = [
        "case",
        "path",
        "seed",
        "commodities",
        "num_nodes",
        "num_physical_links",
        "num_directed_edges",
        "generation_protocol",
        "generation_protocol_ok",
        "metadata_sizes_ok",
        "ignored_fields_ok",
        "node_count_ok",
        "directed_edges_ok",
        "lengths_ok",
        "commodity_lengths_ok",
        "node_range_ok",
        "positivity_ok",
        "no_self_loops",
        "reachable_ok",
        "shared_reverse_cost_ok",
        "repeatable",
        "status",
        "message",
    ]
    run_columns = [
        "solver",
        "case",
        "path",
        "commodities",
        "seed",
        "start_type",
        "batches",
        "phase",
        "round",
        "init_time_s",
        "loop_time_s",
        "algorithm_total_time_s",
        "process_total_time_s",
        "iteration_count",
        "converged",
        "max_iterations_reached",
        "objective",
        "termination_status",
        "mpax_feasibility_polishing_time_s",
        "exit_status",
        "log_file",
    ]
    reference_columns = [
        "case",
        "path",
        "commodities",
        "seed",
        "gurobi_status",
        "gurobi_objective",
        "gurobi_recomputed_objective",
        "reference_total_time_s",
        "reference_error",
        "exit_status",
        "log_file",
        "source_csv",
    ]
    summary_columns = [
        "instance",
        "path",
        "nodes",
        "directed_arcs",
        "commodities",
        "seed",
        "solver",
        "start_type",
        "batches",
        "measured_rounds",
        "successful_rounds",
        "converged_rounds",
        "init_time_s_median",
        "loop_time_s_median",
        "algorithm_total_time_s_median",
        "process_total_time_s_median",
        "iteration_count_median",
        "objective_round1",
        "reference_objective",
        "normalized_suboptimality",
        "reference_status",
        "reference_seed",
        "log_file",
    ]

    write_csv(output_dir / "protocol_validation.csv", protocol_rows, protocol_columns)
    write_csv(output_dir / "raw_runs.csv", runs, run_columns)
    write_csv(output_dir / "reference_objectives.csv", references, reference_columns)
    write_csv(output_dir / "summary.csv", summary, summary_columns)
    for seed in seeds:
        write_runtime_table(
            output_dir / "tables" / f"real_world_speedup_and_loop_seed={seed}.tex",
            seed,
            case_specs,
            summary,
        )
    write_precision_table(
        output_dir / "tables" / "real_world_normalized_suboptimality.tex",
        case_specs,
        summary,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect SNDlib formal logs into CSV and TeX outputs."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("experiments/sndlib_formal/logs"),
        help="directory containing formal experiment logs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/sndlib_formal"),
        help="directory to write CSV and TeX outputs",
    )
    parser.add_argument(
        "--case-specs",
        nargs="*",
        default=[
            "sndlib-abilene:data/sndlib-abilene.txt:12",
            "sndlib-germany50:data/sndlib-germany50.txt:50",
            "sndlib-newyork:data/sndlib-newyork.txt:16",
        ],
        help="case specs in the form case_name:path:commodities",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--warm-batches", type=int, default=10)
    parser.add_argument("--measured-rounds", type=int, default=10)
    parser.add_argument(
        "--reference-csv",
        nargs="*",
        type=Path,
        default=[Path("experiments/sndlib_pretest/reference_objectives.csv")],
        help="Gurobi reference CSV files to reuse; missing files are ignored",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="only validate protocols and write protocol_validation.csv",
    )
    parser.add_argument(
        "--fail-on-validation-error",
        action="store_true",
        help="exit nonzero if any protocol validation row fails",
    )
    args = parser.parse_args()

    case_specs = [parse_case_spec(spec) for spec in args.case_specs]
    protocol_rows = collect_protocol_validation(case_specs, args.seeds)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output_dir / "protocol_validation.csv",
        protocol_rows,
        [
            "case",
            "path",
            "seed",
            "commodities",
            "num_nodes",
            "num_physical_links",
            "num_directed_edges",
            "generation_protocol",
            "generation_protocol_ok",
            "metadata_sizes_ok",
            "ignored_fields_ok",
            "node_count_ok",
            "directed_edges_ok",
            "lengths_ok",
            "commodity_lengths_ok",
            "node_range_ok",
            "positivity_ok",
            "no_self_loops",
            "reachable_ok",
            "shared_reverse_cost_ok",
            "repeatable",
            "status",
            "message",
        ],
    )
    failed = [row for row in protocol_rows if row.get("status") != "pass"]
    if args.validate_only:
        print(f"Wrote {len(protocol_rows)} protocol validation rows to {args.output_dir}")
        if failed and args.fail_on_validation_error:
            raise SystemExit(1)
        return
    if failed and args.fail_on_validation_error:
        print(f"Protocol validation failed for {len(failed)} row(s).", file=sys.stderr)
        raise SystemExit(1)

    runs = parse_pdhg_logs(args.input_dir) + parse_mpax_logs(args.input_dir)
    references = load_references(args.reference_csv) + parse_reference_logs(args.input_dir)
    summary = make_summary(
        runs=runs,
        references=references,
        case_specs=case_specs,
        seeds=args.seeds,
        measured_rounds=args.measured_rounds,
        warm_batches=args.warm_batches,
    )
    write_outputs(
        args.output_dir,
        protocol_rows,
        runs,
        references,
        summary,
        case_specs,
        args.seeds,
    )
    print(
        f"Parsed {len(runs)} formal runs, reused {len(references)} reference rows, "
        f"validated {len(protocol_rows)} protocol rows."
    )
    print(f"Wrote outputs to {args.output_dir}")


if __name__ == "__main__":
    main()

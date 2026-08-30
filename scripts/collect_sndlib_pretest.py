#!/usr/bin/env python3
"""Collect sndlib pretest logs into CSV and TeX outputs."""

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


BEGIN_PDHG_RE = re.compile(
    r"^=+ BEGIN sndlib_pretest "
    r"case=(?P<case>\S+) path=(?P<path>\S+) commodities=(?P<commodities>\d+) "
    r"seed=(?P<seed>\d+) start_type=(?P<start_type>\S+) batches=(?P<batches>\d+) "
    r"phase=(?P<phase>\S+) round=(?P<round>\S+)"
)
END_PDHG_RE = re.compile(
    r"^=+ END sndlib_pretest .* status=(?P<status>\d+)"
)
BEGIN_REF_RE = re.compile(
    r"^=+ BEGIN sndlib_reference "
    r"case=(?P<case>\S+) path=(?P<path>\S+) commodities=(?P<commodities>\d+) "
    r"seed=(?P<seed>\d+)"
)
END_REF_RE = re.compile(r"^=+ END sndlib_reference .* status=(?P<status>\d+)")
INIT_RE = re.compile(r"累计总时间:\s*[-+0-9.eE]+\s*ms\s*\((?P<seconds>[-+0-9.eE]+)\s*s\)")
LOOP_RE = re.compile(r"PDHG total time:\s*(?P<seconds>[-+0-9.eE]+)\s*s")
RUN_TOTAL_RE = re.compile(r"RUN_TOTAL_TIME_SEC:\s*(?P<seconds>[-+0-9.eE]+)")
REFERENCE_TOTAL_RE = re.compile(r"REFERENCE_TOTAL_TIME_SEC:\s*(?P<seconds>[-+0-9.eE]+)")
OBJECTIVE_RE = re.compile(r"PDHG objective:\s*(?:tensor\()? *(?P<objective>[-+0-9.eE]+)")
GUROBI_OBJECTIVE_RE = re.compile(r"Gurobi objective:\s*(?P<objective>[-+0-9.eE]+)")
GUROBI_RECOMPUTED_RE = re.compile(
    r"Gurobi recomputed objective:\s*(?P<objective>[-+0-9.eE]+)"
)
GUROBI_STATUS_RE = re.compile(r"Gurobi status:\s*(?P<status>\S+)")
GUROBI_ERROR_RE = re.compile(
    r"(?P<error>(?:gurobipy\._exception\.)?GurobiError: .+|ModuleNotFoundError: .+|Could not resolve host: .+)"
)
CONVERGED_RE = re.compile(r"Converged at iter\s+(?P<iter>\d+)")
MAX_ITER_RE = re.compile(r"Max iterations reached")
ITER_RE = re.compile(
    r"Iter\s+(?P<iter>\d+)\s+\|\s+r_p=(?P<r_p>[-+0-9.eE]+)\s+\|\s+"
    r"r_d=(?P<r_d>[-+0-9.eE]+)\s+\|\s+r_p_rel=(?P<r_p_rel>[-+0-9.eE]+)\s+\|\s+"
    r"r_d_rel=(?P<r_d_rel>[-+0-9.eE]+)"
)


@dataclass(frozen=True)
class CaseSpec:
    name: str
    path: Path
    commodities: int


def parse_case_spec(spec: str) -> CaseSpec:
    parts = spec.split(":", 2)
    if len(parts) != 3:
        raise ValueError(
            f"invalid case spec {spec!r}; expected case_name:path:commodities"
        )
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


def median_or_empty(values: list[float | None]) -> float | str:
    clean = [value for value in values if value is not None and math.isfinite(value)]
    if not clean:
        return ""
    return statistics.median(clean)


def fmt_float(value: object, digits: int = 4) -> str:
    if value in ("", None):
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return f"{float(value):.{digits}f}"
    return str(value)


def fmt_tex_float(value: object, digits: int = 4) -> str:
    return fmt_float(value, digits=digits)


def validate_case(spec: CaseSpec, seed: int) -> dict[str, object]:
    try:
        instance_a = sndlib_topology.create_sndlib_mcnf_instance(
            spec.path, num_commodities=spec.commodities, seed=seed
        )
        instance_b = sndlib_topology.create_sndlib_mcnf_instance(
            spec.path, num_commodities=spec.commodities, seed=seed
        )
        topology = sndlib_topology.read_sndlib_topology(spec.path)
    except Exception as exc:  # pragma: no cover - surfaced in CSV
        return {
            "case": spec.name,
            "path": str(spec.path),
            "seed": seed,
            "commodities": spec.commodities,
            "status": "fail",
            "message": f"{type(exc).__name__}: {exc}",
        }

    adjacency = instance_a["adjacency"]
    edge_src = np.asarray(instance_a["edge_src"], dtype=np.int64)
    edge_dst = np.asarray(instance_a["edge_dst"], dtype=np.int64)
    edge_cost = np.asarray(instance_a["edge_cost"], dtype=np.float64)
    edge_capacity = np.asarray(instance_a["edge_capacity"], dtype=np.float64)
    commodity_src = np.asarray(instance_a["commodity_src"], dtype=np.int64)
    commodity_dst = np.asarray(instance_a["commodity_dst"], dtype=np.int64)
    commodity_demand = np.asarray(instance_a["commodity_demand"], dtype=np.float64)
    commodity_weight = np.asarray(instance_a["commodity_weight"], dtype=np.float64)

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

    expected_nodes = len(topology.node_ids)
    expected_physical_links = len(topology.links)
    expected_directed_edges = expected_physical_links * 2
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
    no_self_loops = np.all(edge_src != edge_dst) and np.all(
        commodity_src != commodity_dst
    )

    reachable_ok = True
    for src, dst in zip(commodity_src.tolist(), commodity_dst.tolist()):
        reachable = utils.bfs_reachable(adjacency, int(src))
        if int(dst) not in reachable:
            reachable_ok = False
            break

    shared_reverse_cost_ok = True
    edge_pairs: dict[tuple[int, int], float] = {}
    for src, dst, cost in zip(edge_src.tolist(), edge_dst.tolist(), edge_cost.tolist()):
        edge_pairs[(src, dst)] = cost
    for src, dst, cost in zip(edge_src.tolist(), edge_dst.tolist(), edge_cost.tolist()):
        reverse = edge_pairs.get((dst, src))
        if reverse is None or not math.isclose(cost, reverse, rel_tol=0.0, abs_tol=0.0):
            shared_reverse_cost_ok = False
            break

    checks = {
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
    message = (
        "" if status == "pass" else ", ".join(name for name, ok in checks.items() if not ok)
    )

    return {
        "case": spec.name,
        "path": str(spec.path),
        "seed": seed,
        "commodities": spec.commodities,
        "num_nodes": expected_nodes,
        "num_physical_links": expected_physical_links,
        "num_directed_edges": expected_directed_edges,
        "generation_protocol": json.loads(str(instance_a["metadata_json"])).get(
            "generation_protocol", ""
        ),
        "status": status,
        "message": message,
        **checks,
    }


def collect_protocol_validation(case_specs: list[CaseSpec], seed: int) -> list[dict[str, object]]:
    return [validate_case(spec, seed=seed) for spec in case_specs]


def parse_pdhg_logs(input_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    log_paths = sorted(input_dir.glob("pdhg-*.txt"))
    for log_path in log_paths:
        current: dict[str, object] | None = None
        init_time_s: float | None = None
        last_iter: int | None = None

        for raw_line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            begin_match = BEGIN_PDHG_RE.match(raw_line)
            if begin_match:
                data = begin_match.groupdict()
                current = {
                    "case": data["case"],
                    "path": data["path"],
                    "commodities": int(data["commodities"]),
                    "seed": int(data["seed"]),
                    "start_type": data["start_type"],
                    "batches": int(data["batches"]),
                    "phase": data["phase"],
                    "round": data["round"],
                    "log_file": log_path.name,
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

            objective_match = OBJECTIVE_RE.search(raw_line)
            if objective_match:
                current["pdhg_objective"] = parse_float(
                    objective_match.group("objective")
                )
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


def parse_reference_logs(input_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    log_paths = sorted(input_dir.glob("gurobi-*.txt"))
    for log_path in log_paths:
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
                current["gurobi_objective"] = parse_float(
                    objective_match.group("objective")
                )
                continue

            recomputed_match = GUROBI_RECOMPUTED_RE.search(raw_line)
            if recomputed_match:
                current["gurobi_recomputed_objective"] = parse_float(
                    recomputed_match.group("objective")
                )
                continue

            total_match = REFERENCE_TOTAL_RE.search(raw_line)
            if total_match:
                current["reference_total_time_s"] = parse_float(
                    total_match.group("seconds")
                )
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


def make_summary(
    runs: list[dict[str, object]],
    references: list[dict[str, object]],
    case_specs: list[CaseSpec],
    measured_rounds: int,
    warm_batches: int,
    seed: int,
) -> list[dict[str, object]]:
    run_groups: dict[tuple[str, int, int, int], list[dict[str, object]]] = {}
    for run in runs:
        if run.get("phase") != "measured":
            continue
        key = (
            str(run["case"]),
            int(run["seed"]),
            int(run["batches"]),
            0 if run["start_type"] == "cold" else 1,
        )
        run_groups.setdefault(key, []).append(run)

    ref_by_case = {str(row["case"]): row for row in references}
    summary: list[dict[str, object]] = []
    case_order = {spec.name: idx for idx, spec in enumerate(case_specs)}

    for spec in case_specs:
        topology = sndlib_topology.read_sndlib_topology(spec.path)
        for start_type, batches in (("cold", 0), ("warm", warm_batches)):
            key = (spec.name, seed, batches, 0 if start_type == "cold" else 1)
            group = run_groups.get(key, [])
            successful = [row for row in group if int(row.get("exit_status", 1)) == 0]
            iteration_values = [
                float(row["iteration_count"])
                for row in successful
                if isinstance(row.get("iteration_count"), (int, float))
            ]
            init_values = [
                float(row["init_time_s"])
                for row in successful
                if isinstance(row.get("init_time_s"), (int, float))
            ]
            loop_values = [
                float(row["loop_time_s"])
                for row in successful
                if isinstance(row.get("loop_time_s"), (int, float))
            ]
            process_values = [
                float(row["process_total_time_s"])
                for row in successful
                if isinstance(row.get("process_total_time_s"), (int, float))
            ]
            total_values = [
                float(row["algorithm_total_time_s"])
                for row in successful
                if isinstance(row.get("algorithm_total_time_s"), (int, float))
            ]

            round1_row = next(
                (
                    row
                    for row in group
                    if str(row.get("round")) == "1" and int(row.get("exit_status", 1)) == 0
                ),
                None,
            )
            round1_objective = (
                round1_row.get("pdhg_objective")
                if round1_row is not None
                else ""
            )
            reference = ref_by_case.get(spec.name, {})
            gurobi_obj = reference.get("gurobi_recomputed_objective")
            if gurobi_obj in (None, ""):
                gurobi_obj = reference.get("gurobi_objective")
            gurobi_status = reference.get("gurobi_status", "")
            if not gurobi_status and reference.get("exit_status") not in (None, "", 0):
                gurobi_status = "fail"
            normalized_suboptimality: float | str = ""
            if (
                isinstance(round1_objective, (int, float))
                and isinstance(gurobi_obj, (int, float))
                and gurobi_obj != 0.0
            ):
                normalized_suboptimality = abs(
                    float(round1_objective) - float(gurobi_obj)
                ) / abs(float(gurobi_obj))

            summary.append(
                {
                    "instance": spec.name,
                    "path": str(spec.path),
                    "nodes": int(topology.node_ids.__len__()),
                    "directed_arcs": len(topology.links) * 2,
                    "commodities": spec.commodities,
                    "seed": seed,
                    "start_type": start_type,
                    "batches": batches,
                    "measured_rounds": measured_rounds,
                    "successful_rounds": len(successful),
                    "converged_rounds": sum(
                        int(bool(row.get("converged"))) for row in successful
                    ),
                    "init_time_s_median": median_or_empty(init_values),
                    "loop_time_s_median": median_or_empty(loop_values),
                    "algorithm_total_time_s_median": median_or_empty(total_values),
                    "process_total_time_s_median": median_or_empty(process_values),
                    "iteration_count_median": median_or_empty(iteration_values),
                    "pdhg_objective_round1": round1_objective if round1_row else "",
                    "gurobi_objective": gurobi_obj if gurobi_obj is not None else "",
                    "normalized_suboptimality": normalized_suboptimality,
                    "gurobi_status": gurobi_status,
                    "gurobi_exit_status": reference.get("exit_status", ""),
                    "log_file": group[0].get("log_file", "") if group else "",
                    "case_order": case_order[spec.name],
                }
            )

    summary.sort(key=lambda row: (int(row["case_order"]), 0 if row["start_type"] == "cold" else 1))
    for row in summary:
        row.pop("case_order", None)
    return summary


def write_tex_table(path: Path, summary: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llrrrrrrrrrrr}",
        r"\toprule",
        r"Case & Start & $B_{\mathrm{warm}}$ & Init (s) & Loop (s) & Total (s) & Iter. & Obj. r1 & Gurobi obj. & Norm. subopt. & Conv. & Ref. status \\",
        r"\midrule",
    ]
    for row in summary:
        conv = f"{int(row['converged_rounds'])}/{int(row['successful_rounds'])}"
        lines.append(
            " & ".join(
                [
                    str(row["instance"]),
                    str(row["start_type"]),
                    str(row["batches"]),
                    fmt_tex_float(row["init_time_s_median"]),
                    fmt_tex_float(row["loop_time_s_median"]),
                    fmt_tex_float(row["algorithm_total_time_s_median"]),
                    fmt_tex_float(row["iteration_count_median"], digits=0),
                    fmt_tex_float(row["pdhg_objective_round1"], digits=6),
                    fmt_tex_float(row["gurobi_objective"], digits=6),
                    fmt_tex_float(row["normalized_suboptimality"], digits=6),
                    conv,
                    str(row["gurobi_status"]),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{SNDlib pretest summary on protocol-validated real-world topologies.}",
            r"\label{tab:sndlib-pretest-summary}",
            r"\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_rows(
    output_dir: Path,
    protocol_rows: list[dict[str, object]],
    runs: list[dict[str, object]],
    references: list[dict[str, object]],
    summary: list[dict[str, object]],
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
        "pdhg_objective",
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
    ]
    summary_columns = [
        "instance",
        "path",
        "nodes",
        "directed_arcs",
        "commodities",
        "seed",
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
        "pdhg_objective_round1",
        "gurobi_objective",
        "normalized_suboptimality",
        "gurobi_status",
        "gurobi_exit_status",
        "log_file",
    ]

    write_csv(output_dir / "protocol_validation.csv", protocol_rows, protocol_columns)
    write_csv(output_dir / "raw_runs.csv", runs, run_columns)
    write_csv(output_dir / "reference_objectives.csv", references, reference_columns)
    write_csv(output_dir / "summary.csv", summary, summary_columns)
    write_tex_table(output_dir / "tables" / "sndlib_pretest_summary.tex", summary)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect SNDlib pretest logs into CSV and TeX outputs."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("experiments/sndlib_pretest/logs"),
        help="directory containing sndlib pretest logs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/sndlib_pretest"),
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
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="random seed used by the pretest",
    )
    parser.add_argument(
        "--warm-batches",
        type=int,
        default=10,
        help="warm-start batch count",
    )
    parser.add_argument(
        "--measured-rounds",
        type=int,
        default=5,
        help="number of measured rounds per case/start-type",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="only validate protocols and write protocol_validation.csv",
    )
    args = parser.parse_args()

    case_specs = [parse_case_spec(spec) for spec in args.case_specs]
    protocol_rows = collect_protocol_validation(case_specs, seed=args.seed)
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

    if args.validate_only:
        print(f"Wrote protocol validation rows to {args.output_dir / 'protocol_validation.csv'}")
        return

    runs = parse_pdhg_logs(args.input_dir)
    references = parse_reference_logs(args.input_dir)
    summary = make_summary(
        runs=runs,
        references=references,
        case_specs=case_specs,
        measured_rounds=args.measured_rounds,
        warm_batches=args.warm_batches,
        seed=args.seed,
    )
    write_rows(args.output_dir, protocol_rows, runs, references, summary)
    print(
        f"Parsed {len(runs)} PDHG runs, {len(references)} references, "
        f"{len(protocol_rows)} protocol validations."
    )
    print(f"Wrote outputs to {args.output_dir}")


if __name__ == "__main__":
    main()

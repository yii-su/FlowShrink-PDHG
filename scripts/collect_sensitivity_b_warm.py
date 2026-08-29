#!/usr/bin/env python
"""Parse B_warm sensitivity experiment logs into CSV files."""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from pathlib import Path


BEGIN_RUN_RE = re.compile(
    r"^=+ BEGIN sensitivity_b_warm "
    r"case=(?P<case>\S+) N=(?P<N>\d+) k=(?P<k>\d+) K=(?P<K>\d+) "
    r"seed=(?P<seed>\d+) batches=(?P<batches>\d+) "
    r"measured_round=(?P<measured_round>\d+)"
    r"(?: start_type=(?P<start_type>\S+))?"
)
END_RUN_RE = re.compile(r"^=+ END sensitivity_b_warm .* status=(?P<status>\d+)")
BEGIN_REF_RE = re.compile(
    r"^=+ BEGIN reference case=(?P<case>\S+) N=(?P<N>\d+) "
    r"k=(?P<k>\d+) K=(?P<K>\d+) seed=(?P<seed>\d+)"
)
END_REF_RE = re.compile(r"^=+ END reference .* status=(?P<status>\d+)")
INIT_RE = re.compile(r"累计总时间:\s*[-+0-9.eE]+\s*ms\s*\((?P<seconds>[-+0-9.eE]+)\s*s\)")
LOOP_RE = re.compile(r"PDHG total time:\s*(?P<seconds>[-+0-9.eE]+)\s*s")
TOTAL_RE = re.compile(r"RUN_TOTAL_TIME_SEC:\s*(?P<seconds>[-+0-9.eE]+)")
REFERENCE_TOTAL_RE = re.compile(r"REFERENCE_TOTAL_TIME_SEC:\s*(?P<seconds>[-+0-9.eE]+)")
OBJECTIVE_RE = re.compile(r"PDHG objective:\s*(?:tensor\()? *(?P<objective>[-+0-9.eE]+)")
GUROBI_OBJECTIVE_RE = re.compile(r"Gurobi objective:\s*(?P<objective>[-+0-9.eE]+)")
GUROBI_RECOMPUTED_RE = re.compile(
    r"Gurobi recomputed objective:\s*(?P<objective>[-+0-9.eE]+)"
)
GUROBI_STATUS_RE = re.compile(r"Gurobi status:\s*(?P<status>\S+)")
REFERENCE_ERROR_RE = re.compile(
    r"(?P<error>(?:gurobipy\._exception\.)?GurobiError: .+|ModuleNotFoundError: .+)"
)
REFERENCE_INTERRUPT_RE = re.compile(r"Interrupt request received")
CONVERGED_RE = re.compile(r"Converged at iter\s+(?P<iter>\d+)")
MAX_ITER_RE = re.compile(r"Max iterations reached")
ITER_RE = re.compile(
    r"Iter\s+(?P<iter>\d+)\s+\|\s+r_p=(?P<r_p>[-+0-9.eE]+)\s+\|\s+"
    r"r_d=(?P<r_d>[-+0-9.eE]+)\s+\|\s+r_p_rel=(?P<r_p_rel>[-+0-9.eE]+)"
    r"\s+\|\s+r_d_rel=(?P<r_d_rel>[-+0-9.eE]+)"
)


def parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def parse_pdhg_logs(input_dir: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    runs: list[dict[str, object]] = []
    residuals: list[dict[str, object]] = []

    log_paths = sorted(input_dir.glob("batches=*.txt")) + sorted(
        input_dir.glob("cold_start*.txt")
    )
    for log_path in log_paths:
        current: dict[str, object] | None = None
        init_time_s: float | None = None
        last_iter: int | None = None

        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            begin_match = BEGIN_RUN_RE.match(line)
            if begin_match:
                data = begin_match.groupdict()
                current = {
                    "start_type": data.get("start_type") or "warm",
                    "case": data["case"],
                    "N": int(data["N"]),
                    "k": int(data["k"]),
                    "K": int(data["K"]),
                    "seed": int(data["seed"]),
                    "batches": int(data["batches"]),
                    "measured_round": int(data["measured_round"]),
                    "is_warmup": int(data["measured_round"]) == 0,
                    "log_file": log_path.name,
                    "converged": False,
                    "max_iterations_reached": False,
                }
                init_time_s = None
                last_iter = None
                continue

            if current is None:
                continue

            init_match = INIT_RE.search(line)
            if init_match:
                init_time_s = parse_float(init_match.group("seconds"))
                current["init_time_s"] = init_time_s
                continue

            loop_match = LOOP_RE.search(line)
            if loop_match:
                current["loop_time_s"] = parse_float(loop_match.group("seconds"))
                continue

            total_match = TOTAL_RE.search(line)
            if total_match:
                current["total_runtime_s"] = parse_float(total_match.group("seconds"))
                continue

            objective_match = OBJECTIVE_RE.search(line)
            if objective_match:
                current["pdhg_objective"] = parse_float(objective_match.group("objective"))
                continue

            converged_match = CONVERGED_RE.search(line)
            if converged_match:
                current["converged"] = True
                current["iteration_count"] = int(converged_match.group("iter"))
                continue

            if MAX_ITER_RE.search(line):
                current["max_iterations_reached"] = True
                if last_iter is not None:
                    current["iteration_count"] = last_iter
                continue

            iter_match = ITER_RE.search(line)
            if iter_match:
                data = iter_match.groupdict()
                last_iter = int(data["iter"])
                residuals.append(
                    {
                        "start_type": current.get("start_type", "warm"),
                        "case": current["case"],
                        "N": current["N"],
                        "k": current["k"],
                        "K": current["K"],
                        "seed": current["seed"],
                        "batches": current["batches"],
                        "measured_round": current["measured_round"],
                        "iteration": last_iter,
                        "r_p": parse_float(data["r_p"]),
                        "r_d": parse_float(data["r_d"]),
                        "r_p_rel": parse_float(data["r_p_rel"]),
                        "r_d_rel": parse_float(data["r_d_rel"]),
                    }
                )
                continue

            end_match = END_RUN_RE.match(line)
            if end_match:
                current["exit_status"] = int(end_match.group("status"))
                if "iteration_count" not in current and last_iter is not None:
                    current["iteration_count"] = last_iter
                if "init_time_s" not in current and init_time_s is not None:
                    current["init_time_s"] = init_time_s
                runs.append(current)
                current = None

    return runs, residuals


def parse_reference_log(input_dir: Path) -> list[dict[str, object]]:
    reference_log = input_dir / "reference_solution.txt"
    references: list[dict[str, object]] = []
    if not reference_log.exists():
        return references

    current: dict[str, object] | None = None
    for line in reference_log.read_text(encoding="utf-8", errors="replace").splitlines():
        begin_match = BEGIN_REF_RE.match(line)
        if begin_match:
            data = begin_match.groupdict()
            current = {
                "case": data["case"],
                "N": int(data["N"]),
                "k": int(data["k"]),
                "K": int(data["K"]),
                "seed": int(data["seed"]),
                "log_file": reference_log.name,
            }
            continue

        if current is None:
            continue

        status_match = GUROBI_STATUS_RE.search(line)
        if status_match:
            current["gurobi_status"] = status_match.group("status")
            continue

        objective_match = GUROBI_OBJECTIVE_RE.search(line)
        if objective_match:
            current["gurobi_objective"] = parse_float(objective_match.group("objective"))
            continue

        recomputed_match = GUROBI_RECOMPUTED_RE.search(line)
        if recomputed_match:
            current["gurobi_recomputed_objective"] = parse_float(
                recomputed_match.group("objective")
            )
            continue

        total_match = REFERENCE_TOTAL_RE.search(line)
        if total_match:
            current["reference_total_time_s"] = parse_float(total_match.group("seconds"))
            continue

        error_match = REFERENCE_ERROR_RE.search(line)
        if error_match:
            current["reference_error"] = error_match.group("error")
            continue

        if REFERENCE_INTERRUPT_RE.search(line):
            current["reference_error"] = "Interrupt request received"
            continue

        end_match = END_REF_RE.match(line)
        if end_match:
            current["exit_status"] = int(end_match.group("status"))
            references.append(current)
            current = None

    return references


def median_or_empty(values: list[float | None]) -> float | str:
    clean = [value for value in values if value is not None and math.isfinite(value)]
    if not clean:
        return ""
    return statistics.median(clean)


def make_summary(
    runs: list[dict[str, object]], references: list[dict[str, object]]
) -> list[dict[str, object]]:
    reference_by_case = {
        (row["case"], row["N"], row["k"], row["K"], row["seed"]): row
        for row in references
    }
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for run in runs:
        if run.get("is_warmup"):
            continue
        key = (
            run.get("start_type", "warm"),
            run["case"],
            run["N"],
            run["k"],
            run["K"],
            run["seed"],
            run["batches"],
        )
        groups.setdefault(key, []).append(run)

    summary: list[dict[str, object]] = []
    case_order = {"small": 0, "medium": 1, "large": 2}

    def sort_key(item: tuple[tuple[object, ...], list[dict[str, object]]]) -> tuple[object, ...]:
        key = item[0]
        start_type = str(key[0])
        case = str(key[1])
        start_order = {"warm": 0, "cold": 1}
        return (
            case_order.get(case, 99),
            key[2],
            key[3],
            key[4],
            start_order.get(start_type, 99),
            key[6],
        )

    for key, group_runs in sorted(groups.items(), key=sort_key):
        start_type, case, N, k, K, seed, batches = key
        reference = reference_by_case.get((case, N, k, K, seed), {})
        gurobi_obj = reference.get("gurobi_recomputed_objective")
        if gurobi_obj in (None, ""):
            gurobi_obj = reference.get("gurobi_objective")
        pdhg_objectives = [
            run.get("pdhg_objective")
            for run in group_runs
            if isinstance(run.get("pdhg_objective"), float)
        ]
        pdhg_objective_median = median_or_empty(pdhg_objectives)  # type: ignore[arg-type]
        normalized_suboptimality: float | str = ""
        if (
            isinstance(pdhg_objective_median, float)
            and isinstance(gurobi_obj, float)
            and gurobi_obj != 0.0
        ):
            normalized_suboptimality = abs(pdhg_objective_median - gurobi_obj) / gurobi_obj

        measured_rounds = len(group_runs)
        successful_rounds = sum(int(run.get("exit_status", 1) == 0) for run in group_runs)
        converged_rounds = sum(int(bool(run.get("converged"))) for run in group_runs)
        first_round = min(group_runs, key=lambda row: int(row["measured_round"]))

        summary.append(
            {
                "start_type": start_type,
                "case": case,
                "N": N,
                "k": k,
                "K": K,
                "seed": seed,
                "batches": batches,
                "measured_rounds": measured_rounds,
                "successful_rounds": successful_rounds,
                "converged_rounds": converged_rounds,
                "init_time_s_median": median_or_empty(
                    [run.get("init_time_s") for run in group_runs]  # type: ignore[list-item]
                ),
                "loop_time_s_median": median_or_empty(
                    [run.get("loop_time_s") for run in group_runs]  # type: ignore[list-item]
                ),
                "total_runtime_s_median": median_or_empty(
                    [run.get("total_runtime_s") for run in group_runs]  # type: ignore[list-item]
                ),
                "iteration_count": first_round.get("iteration_count", ""),
                "pdhg_objective_median": pdhg_objective_median,
                "gurobi_objective": gurobi_obj if gurobi_obj is not None else "",
                "normalized_suboptimality": normalized_suboptimality,
                "gurobi_status": reference.get("gurobi_status", ""),
            }
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect CSV data from B_warm sensitivity experiment logs."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("experiments/sensitivity_b_warm/logs"),
        help="directory containing batches=*.txt and reference_solution.txt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/sensitivity_b_warm"),
        help="directory to write CSV outputs",
    )
    args = parser.parse_args()

    runs, residuals = parse_pdhg_logs(args.input_dir)
    references = parse_reference_log(args.input_dir)
    summary = make_summary(runs, references)

    run_columns = [
        "start_type",
        "case",
        "N",
        "k",
        "K",
        "seed",
        "batches",
        "measured_round",
        "is_warmup",
        "init_time_s",
        "loop_time_s",
        "total_runtime_s",
        "iteration_count",
        "converged",
        "max_iterations_reached",
        "pdhg_objective",
        "exit_status",
        "log_file",
    ]
    residual_columns = [
        "start_type",
        "case",
        "N",
        "k",
        "K",
        "seed",
        "batches",
        "measured_round",
        "iteration",
        "r_p",
        "r_d",
        "r_p_rel",
        "r_d_rel",
    ]
    reference_columns = [
        "case",
        "N",
        "k",
        "K",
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
        "start_type",
        "case",
        "N",
        "k",
        "K",
        "seed",
        "batches",
        "measured_rounds",
        "successful_rounds",
        "converged_rounds",
        "init_time_s_median",
        "loop_time_s_median",
        "total_runtime_s_median",
        "iteration_count",
        "pdhg_objective_median",
        "gurobi_objective",
        "normalized_suboptimality",
        "gurobi_status",
    ]

    write_csv(args.output_dir / "raw_runs.csv", runs, run_columns)
    write_csv(args.output_dir / "residuals.csv", residuals, residual_columns)
    write_csv(args.output_dir / "reference_objectives.csv", references, reference_columns)
    write_csv(args.output_dir / "summary.csv", summary, summary_columns)

    print(f"Parsed {len(runs)} PDHG runs, {len(residuals)} residual rows, {len(references)} references.")
    print(f"Wrote CSV files to {args.output_dir}")


if __name__ == "__main__":
    main()

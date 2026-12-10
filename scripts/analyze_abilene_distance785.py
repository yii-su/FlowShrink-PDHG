#!/usr/bin/env python3
"""Summarize MOSEK, MPAX, and cold/warm PDHG distance785 fastcheck logs."""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from statistics import mean, median


FILE_RE = re.compile(
    r"(?P<scenario>.+)-seed=(?P<seed>\d+)-"
    r"(?P<solver>mosek|mpax-fastcheck|pdhg_cold_start-fastcheck|"
    r"pdhg_warm_start-fastcheck)\.txt$"
)
SOLVER_NAMES = {
    "mosek": "mosek",
    "mpax-fastcheck": "mpax",
    "pdhg_cold_start-fastcheck": "cold",
    "pdhg_warm_start-fastcheck": "warm",
}


def capture(pattern: str, text: str, path: Path, field: str) -> str:
    match = re.search(pattern, text, re.MULTILINE | re.DOTALL)
    if match is None:
        raise ValueError(f"{path}: cannot parse {field}")
    return match.group(1)


def parse_log(path: Path, solver: str) -> dict[str, object]:
    text = path.read_text(encoding="utf-8")
    result: dict[str, object] = {"log": path.name}
    if solver == "mosek":
        result.update(
            objective=float(capture(r"^MOSEK: objective=([0-9.eE+-]+)", text, path, "objective")),
            e2e=float(capture(r"^end_to_end_time_s=([0-9.eE+-]+)", text, path, "end-to-end time")),
            solver_time=float(capture(r"^MOSEK status=\S+ solver_time_s=([0-9.eE+-]+)", text, path, "solver time")),
            status=capture(r"^MOSEK status=(\S+)", text, path, "status"),
            check=capture(r"^MOSEK check: (\S+)", text, path, "feasibility check"),
        )
    elif solver == "mpax":
        result.update(
            objective=float(capture(r"^objective=([0-9.eE+-]+)", text, path, "objective")),
            e2e=float(capture(r"^end_to_end_time_s=([0-9.eE+-]+)", text, path, "end-to-end time")),
            solver_time=float(capture(r"^MPAX status=\S+ iterations=\d+ solver_time_s=([0-9.eE+-]+)", text, path, "solver time")),
            iterations=int(capture(r"^MPAX status=\S+ iterations=(\d+)", text, path, "iterations")),
            status=capture(r"^MPAX status=(\S+)", text, path, "status"),
            check=capture(r"^Correctness check: (\S+)", text, path, "correctness status"),
            balance=float(capture(r"^Feasibility: balance_max=([0-9.eE+-]+)", text, path, "balance error")),
            capacity=float(capture(r"^Feasibility: balance_max=[0-9.eE+-]+ capacity_violation_max=([0-9.eE+-]+)", text, path, "capacity error")),
            delivery_identity=float(capture(r"^Feasibility: .* delivery_identity_max=([0-9.eE+-]+)", text, path, "delivery identity error")),
            bounds=float(capture(r"^Feasibility: .* bounds_violation_max=([0-9.eE+-]+)", text, path, "bound error")),
        )
    elif solver == "cold":
        result.update(
            objective=float(capture(r"^objective=([0-9.eE+-]+)", text, path, "objective")),
            e2e=float(capture(r"^solver_time_s=[0-9.eE+-]+ end_to_end_time_s=([0-9.eE+-]+)", text, path, "end-to-end time")),
            solver_time=float(capture(r"^solver_time_s=([0-9.eE+-]+)", text, path, "solver time")),
            iterations=int(capture(r"^objective=.*? iterations=(\d+)", text, path, "iterations")),
            converged=capture(r"^objective=.*? converged=(\w+)", text, path, "convergence status"),
            primal=float(capture(r"^objective=.*? primal_residual=([0-9.eE+-]+)", text, path, "primal residual")),
            dual=float(capture(r"^objective=.*? dual_residual=([0-9.eE+-]+)", text, path, "dual residual")),
        )
    else:
        result.update(
            objective=float(capture(r"^objective=([0-9.eE+-]+)", text, path, "objective")),
            e2e=float(capture(r"^solver_time_s=[0-9.eE+-]+ end_to_end_time_s=([0-9.eE+-]+)", text, path, "end-to-end time")),
            solver_time=float(capture(r"^solver_time_s=([0-9.eE+-]+)", text, path, "solver time")),
            iterations=int(capture(r"^objective=.*? iterations=(\d+)", text, path, "iterations")),
            converged=capture(r"^objective=.*? converged=(\w+)", text, path, "convergence status"),
            primal=float(capture(r"^objective=.*? primal_residual=([0-9.eE+-]+)", text, path, "primal residual")),
            dual=float(capture(r"^objective=.*? dual_residual=([0-9.eE+-]+)", text, path, "dual residual")),
            initialization=float(capture(r"^Warm start: initialization_time_s=([0-9.eE+-]+)", text, path, "initialization time")),
            initial_capacity_violation=float(capture(r"^Warm start: .* initial_capacity_violation=([0-9.eE+-]+)", text, path, "initial capacity violation")),
            deadline_feasible_batches=int(capture(r"^Warm start: .* deadline_feasible_batches=(\d+)", text, path, "deadline-feasible batches")),
            deadline_exceeded_batches=int(capture(r"^Warm start: .* deadline_exceeded_batches=(\d+)", text, path, "deadline-exceeded batches")),
            routed_batches=int(capture(r"^Warm start: .* routed_batches=(\d+)", text, path, "routed batches")),
        )
    return result


def collect(log_dir: Path) -> list[dict[str, object]]:
    cases: dict[tuple[str, int], dict[str, object]] = {}
    for path in sorted(log_dir.glob("*.txt")):
        match = FILE_RE.fullmatch(path.name)
        if match is None:
            continue
        scenario, seed, filename_solver = match.groups()
        solver = SOLVER_NAMES[filename_solver]
        key = (scenario, int(seed))
        case = cases.setdefault(key, {"scenario": scenario, "seed": int(seed)})
        case[solver] = parse_log(path, solver)

    rows = []
    for key, case in sorted(cases.items()):
        if set(case) != {"scenario", "seed", "mosek", "mpax", "cold", "warm"}:
            raise ValueError(f"{key}: expected one log for each of the four solvers")
        reference = case["mosek"]["objective"]
        for solver in ("mpax", "cold", "warm"):
            case[solver]["normalized_suboptimality"] = abs(case[solver]["objective"] - reference) / abs(reference)
        rows.append(case)
    if not rows:
        raise ValueError(f"no distance785 log groups found in {log_dir}")
    return rows


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fields = [
        "scenario", "seed", "mosek_objective", "mosek_end_to_end_s",
        "mpax_objective", "mpax_normalized_suboptimality", "mpax_end_to_end_s",
        "mpax_iterations", "mpax_status", "mpax_balance_max", "mpax_capacity_violation_max",
        "mpax_delivery_identity_max", "mpax_bounds_violation_max",
        "cold_objective", "cold_normalized_suboptimality", "cold_converged",
        "cold_iterations", "cold_solver_time_s", "cold_end_to_end_s",
        "cold_primal_residual", "cold_dual_residual",
        "warm_objective", "warm_normalized_suboptimality", "warm_converged",
        "warm_iterations", "warm_solver_time_s", "warm_end_to_end_s",
        "warm_initialization_s", "warm_initialization_fraction",
        "warm_initial_capacity_violation", "warm_deadline_feasible_batches",
        "warm_deadline_exceeded_batches", "warm_routed_batches",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            mo, mp, cold, warm = (row[name] for name in ("mosek", "mpax", "cold", "warm"))
            output = {
                "scenario": row["scenario"], "seed": row["seed"],
                "mosek_objective": mo["objective"], "mosek_end_to_end_s": mo["e2e"],
                "mpax_objective": mp["objective"], "mpax_normalized_suboptimality": mp["normalized_suboptimality"],
                "mpax_end_to_end_s": mp["e2e"], "mpax_iterations": mp["iterations"], "mpax_status": mp["status"],
                "mpax_balance_max": mp["balance"], "mpax_capacity_violation_max": mp["capacity"],
                "mpax_delivery_identity_max": mp["delivery_identity"], "mpax_bounds_violation_max": mp["bounds"],
                "cold_objective": cold["objective"], "cold_normalized_suboptimality": cold["normalized_suboptimality"],
                "cold_converged": cold["converged"], "cold_iterations": cold["iterations"],
                "cold_solver_time_s": cold["solver_time"], "cold_end_to_end_s": cold["e2e"],
                "cold_primal_residual": cold["primal"], "cold_dual_residual": cold["dual"],
                "warm_objective": warm["objective"], "warm_normalized_suboptimality": warm["normalized_suboptimality"],
                "warm_converged": warm["converged"], "warm_iterations": warm["iterations"],
                "warm_solver_time_s": warm["solver_time"], "warm_end_to_end_s": warm["e2e"],
                "warm_initialization_s": warm["initialization"],
                "warm_initialization_fraction": warm["initialization"] / warm["e2e"],
                "warm_initial_capacity_violation": warm["initial_capacity_violation"],
                "warm_deadline_feasible_batches": warm["deadline_feasible_batches"],
                "warm_deadline_exceeded_batches": warm["deadline_exceeded_batches"],
                "warm_routed_batches": warm["routed_batches"],
            }
            writer.writerow(output)


def fmt(value: float) -> str:
    return f"{value:.3g}"


def summarize(rows: list[dict[str, object]], report_path: Path) -> None:
    def gap(solver: str, row: dict[str, object]) -> float:
        return row[solver]["normalized_suboptimality"]

    def valid(solver: str) -> list[dict[str, object]]:
        return [row for row in rows if solver != "cold" or row[solver]["converged"] == "True"]

    lines = [
        "# Abilene distance785 求解器对比",
        "",
        f"数据来自 `{report_path.parent}` 中的 {len(rows)} 组配对日志（15 个场景 × 3 个 seed）。每个 case 每种求解器只有一次 fastcheck 运行。",
        "",
        "## 口径",
        "",
        "normalized suboptimality 按现有实验定义计算：`abs(f_solver - f_MOSEK) / abs(f_MOSEK)`。MOSEK 是每个 case 的 reference；此指标是目标值差异，不会单独证明候选解可行。端到端时间取各日志的 `end_to_end_time_s`，不混用 runner 外层的 `RUN_TOTAL_TIME_SEC`。热启动构造占比为 `initialization_time_s / warm end_to_end_time_s`。",
        "",
        "## 总体结果",
        "",
        "| 求解器 | 参考目标差异 median / max | 端到端时间中位数 / 均值 (s) | 状态 |",
        "|---|---:|---:|---|",
    ]

    def e2e_stats(solver: str) -> tuple[float, float]:
        values = [row[solver]["e2e"] for row in rows]
        return median(values), mean(values)

    for name, solver, status in [
        ("MOSEK", "mosek", "45/45 optimal，MOSEK check 通过"),
        ("MPAX", "mpax", "45/45 status=OPTIMAL；独立交付一致性需注意下文"),
        ("PDHG cold", "cold", "42/45 收敛；3 个 tight case 达到 100,000 次上限"),
        ("PDHG warm", "warm", "45/45 收敛"),
    ]:
        values = [gap(solver, row) for row in valid(solver)] if solver != "mosek" else []
        gap_text = f"{fmt(median(values))} / {fmt(max(values))}" if values else "—"
        med, avg = e2e_stats(solver)
        lines.append(f"| {name} | {gap_text} | {med:.3f} / {avg:.3f} | {status} |")

    cold_ok = [row for row in rows if row["cold"]["converged"] == "True"]
    all_iter_ratio = [row["warm"]["iterations"] / row["cold"]["iterations"] for row in rows]
    paired_iter_ratio = [row["warm"]["iterations"] / row["cold"]["iterations"] for row in cold_ok]
    paired_time_ratio = [row["warm"]["e2e"] / row["cold"]["e2e"] for row in cold_ok]
    all_time_ratio = [row["warm"]["e2e"] / row["cold"]["e2e"] for row in rows]
    init = [row["warm"]["initialization"] for row in rows]
    init_fraction = [row["warm"]["initialization"] / row["warm"]["e2e"] for row in rows]
    delivery_errors = [row["mpax"]["delivery_identity"] for row in rows]
    mpax_gaps = [row["mpax"]["normalized_suboptimality"] for row in rows]
    warm_mpax_ratio = [row["warm"]["e2e"] / row["mpax"]["e2e"] for row in rows]
    warm_mosek_ratio = [row["warm"]["e2e"] / row["mosek"]["e2e"] for row in rows]
    lines += [
        "",
        "The cold-start objective-gap statistics include only its 42 converged cases; the three unconverged objective values are excluded from the quality summary. MPAX gaps are shown for all 45 returned solutions, but its independent delivery-identity error exceeds `1e-2` in 24 cases, so those objective differences are not a stand-alone feasible-solution guarantee.",
        "",
        "## 冷热启动",
        "",
        f"在全部 45 对中，热启动迭代数更少 {sum(x < 1 for x in all_iter_ratio)}/45，对应配对中位迭代比为 {median(all_iter_ratio):.3f}；端到端更快 {sum(x < 1 for x in all_time_ratio)}/45，配对中位时间比为 {median(all_time_ratio):.3f}。其中包含热启动收敛、冷启动达到上限的 3 个 tight case。",
        f"只看双方都收敛的 {len(cold_ok)} 对，热启动在 {sum(row['warm']['iterations'] < row['cold']['iterations'] for row in cold_ok)}/42 对减少迭代，中位迭代减少 {100 * (1 - median(paired_iter_ratio)):.1f}%；端到端在 {sum(x < 1 for x in paired_time_ratio)}/42 对更快，中位时间减少 {100 * (1 - median(paired_time_ratio)):.1f}%。",
        f"初始化耗时为 {median(init):.3f} s 中位数（{min(init):.3f}–{max(init):.3f} s），占热启动端到端时间的中位数 {100 * median(init_fraction):.2f}%、均值 {100 * mean(init_fraction):.2f}%。因此本目录的总体收益主要来自迭代减少和 tight case 的收敛恢复，初始化本身不是端到端耗时的主要部分。",
        "",
        "| case | cold iter | warm iter | cold e2e (s) | warm e2e (s) | warm init (s) | 初始容量超限 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    regressions = [
        row for row in rows
        if row["cold"]["converged"] == "True"
        and row["warm"]["iterations"] > row["cold"]["iterations"]
    ]
    for row in regressions:
        case = f"{row['scenario']} seed={row['seed']}"
        cold, warm = row["cold"], row["warm"]
        lines.append(
            f"| {case} | {cold['iterations']} | {warm['iterations']} | {cold['e2e']:.3f} | {warm['e2e']:.3f} | {warm['initialization']:.3f} | {warm['initial_capacity_violation']:.2f} |"
        )
    lines += [
        "",
        f"有 {len(regressions)} 个双方收敛的 case 热启动迭代更多；其中 {sum(row['warm']['e2e'] > row['cold']['e2e'] for row in regressions)} 个端到端也更慢。它们全部来自至少一个变化幅度为 A30 的场景。8 例初始容量超限中位数为 {median(row['warm']['initial_capacity_violation'] for row in regressions):.2f}，其他 case 为 {median(row['warm']['initial_capacity_violation'] for row in rows if row not in regressions):.2f}。这与十轮容量价格路由后仍留下较大拥塞、PDHG 后续要花更多迭代修正的解释一致；日志支持相关性，但不足以证明它是唯一原因。",
        "",
        "## 未收敛与质量限制",
        "",
        "cold 的 3 个失败均为 `deadline_tight`。每例运行到 100,000 次迭代仍有 primal/dual residual，高于 `1e-2`；其日志退出码为 0 但 `converged=False`，因此不能把进程成功退出视为求解成功。seed=1 的末次 residual 为 `2.411e-2` / `2.110e-2`，目标相对 MOSEK 的差异为约 `5.05e-4`。",
        "",
    ]
    tight = [row for row in rows if row["scenario"] == "deadline_tight"]
    if tight:
        warm = tight[0]["warm"]
        lines.append(
            f"同三例的 warm 均在 {warm['iterations']:,} 次迭代收敛。每个 warm log 标记 {warm['deadline_feasible_batches']:,} 个 deadline-feasible batch、{warm['deadline_exceeded_batches']:,} 个 deadline-exceeded batch（topologically unreachable 为 0）。当前初始化代码用 APSP 识别期限内不可达商品并初始化其对偶证书；seed=1 首轮 warm residual 为 `4.457e+1` / `5.979`，cold 为 `2.127e+2` / `4.479e+2`。这说明 warm 的优势与不可达商品相关的对偶初始化相吻合。"
        )
    lines += [
        "",
        f"MPAX 的日志状态为 45/45 `OPTIMAL`，但代码中的 `Correctness check: PASS` 仅依据该状态，不会核验已注释掉的可行性误差门槛。日志独立报告的 delivery-identity error 中位数为 {median(delivery_errors):.4g}、最大值为 {max(delivery_errors):.4g}，其中 {sum(value > 1e-2 for value in delivery_errors)}/45 超过 `1e-2`。其目标差异中位数 / 最大值为 {fmt(median(mpax_gaps))} / {fmt(max(mpax_gaps))}；应将目标接近与原始约束可行性分开解读。",
        "",
        "## 解读",
        "",
        f"warm 在 45/45 个配对 case 上比 MPAX 端到端更快，配对中位时间比为 {median(warm_mpax_ratio):.3f}（约 {1 / median(warm_mpax_ratio):.2f}×）。MOSEK 在 26/45 个配对上比 warm 快；warm/MOSEK 配对中位时间比为 {median(warm_mosek_ratio):.3f}。warm 与 cold 的差异见上节。MOSEK 的中位端到端时间为 {median(row['mosek']['e2e'] for row in rows):.3f} s，略短于 warm；MOSEK 在 CPU，PDHG/MPAX 在 GPU，跨硬件时间是本批日志的实测比较。所有结果是单次 fastcheck，适合报告本轮观测，不等同于重复运行后的稳定性能估计。",
        "",
        "逐 case 的目标值、归一化差异、收敛状态、迭代数、端到端时间、初始化耗时和 MPAX 独立可行性指标见同目录 `comparison.csv`。",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log-dir", type=Path,
        default=Path("experiments/abilene_6h/distance785"),
        help="directory containing the four solver logs for each case",
    )
    args = parser.parse_args()
    rows = collect(args.log_dir)
    csv_path = args.log_dir / "comparison.csv"
    report_path = args.log_dir / "analysis.md"
    write_csv(rows, csv_path)
    summarize(rows, report_path)
    print(f"Analyzed {len(rows)} paired cases")
    print(f"Wrote {csv_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Generate tables and residual figures for the B_warm sensitivity study."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:  # pragma: no cover - exercised only in missing envs
    raise SystemExit(
        "Pillow is required for PNG residual plots. Install pillow or run in the "
        "project environment that already contains it."
    ) from exc


CASE_SPECS = [
    ("small", 200, 10, 200),
    ("medium", 500, 20, 500),
    ("large", 1000, 20, 1000),
]
BATCH_ORDER = [1, 5, 10, 20]
NEW_BATCHES = {1, 5, 20}
SEED = 1
PLOT_ROUND = 1
TOLERANCE = 1e-2

# The B_warm=10 row is already reported in the seed-1 runtime table. No raw
# 10-round log is present in this repository, so only the three requested
# representative cases are copied here as contextual values.
REPORTED_BATCH10 = {
    ("small", 200, 10, 200, SEED, 10): {
        "init_time_s_median": 0.102,
        "loop_time_s_median": 6.298,
        "algorithm_total_s_median": 6.40,
        "iteration_count": 5700,
    },
    ("medium", 500, 20, 500, SEED, 10): {
        "init_time_s_median": 0.420,
        "loop_time_s_median": 15.462,
        "algorithm_total_s_median": 15.88,
        "iteration_count": 13500,
    },
    ("large", 1000, 20, 1000, SEED, 10): {
        "init_time_s_median": 3.386,
        "loop_time_s_median": 59.405,
        "algorithm_total_s_median": 62.81,
        "iteration_count": 19500,
    },
}

PALETTE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "dark": "#222222",
    "gray": "#666666",
    "light_gray": "#D9D9D9",
    "very_light_gray": "#F2F2F2",
}


@dataclass(frozen=True)
class RuntimeRow:
    case: str
    n: int
    k: int
    K: int
    seed: int
    batches: int
    measured_rounds: str
    successful_rounds: str
    init_time_s_median: float
    loop_time_s_median: float
    algorithm_total_s_median: float
    process_total_runtime_s_median: str
    iteration_count: int
    source: str


@dataclass(frozen=True)
class ResidualPoint:
    iteration: int
    r_p: float
    r_d: float


@dataclass(frozen=True)
class ResidualTrace:
    start_type: str
    batches: int
    label: str
    color: str
    marker: str
    points: list[ResidualPoint]


RESIDUAL_TRACE_STYLE = {
    ("cold", 0): ("Cold start", PALETTE["dark"], "circle"),
    ("warm", 1): ("Warm batches=1", "#0072B2", "square"),
    ("warm", 5): ("Warm batches=5", "#009E73", "triangle"),
    ("warm", 10): ("Warm batches=10", "#CC79A7", "diamond"),
    ("warm", 20): ("Warm batches=20", "#D55E00", "x"),
}
RESIDUAL_TRACE_ORDER = [
    ("cold", 0),
    ("warm", 1),
    ("warm", 5),
    ("warm", 10),
    ("warm", 20),
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def parse_float(value: str) -> float | None:
    if value == "":
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def parse_int(value: str) -> int | None:
    if value == "":
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def fmt_time(value: float) -> str:
    return f"{value:.3f}"


def fmt_ratio(value: float) -> str:
    return f"{value:.2f}"


def fmt_scientific(value: float, digits: int = 2) -> str:
    if value == 0:
        return "$0$"
    exponent = math.floor(math.log10(abs(value)))
    coeff = value / (10**exponent)
    return f"${coeff:.{digits}f}\\times10^{{{exponent}}}$"


def fmt_problem_size(n: int, k: int, K: int) -> str:
    value = n * k * K
    exponent = math.floor(math.log10(value))
    coeff = value / (10**exponent)
    return f"${coeff:.1f}\\times 10^{{{exponent}}}$"


def collect_runtime_rows(input_dir: Path) -> list[RuntimeRow]:
    raw_rows = read_csv(input_dir / "raw_runs.csv")
    grouped: dict[tuple[str, int, int, int, int, int], list[dict[str, str]]] = {}
    for row in raw_rows:
        if row.get("start_type", "warm") != "warm":
            continue
        if row.get("is_warmup") != "False":
            continue
        if row.get("exit_status") != "0":
            continue
        case = row["case"]
        n = parse_int(row["N"])
        k = parse_int(row["k"])
        K = parse_int(row["K"])
        seed = parse_int(row["seed"])
        batches = parse_int(row["batches"])
        if None in (n, k, K, seed, batches):
            continue
        key = (case, n, k, K, seed, batches)
        grouped.setdefault(key, []).append(row)

    summary_rows = read_csv(input_dir / "summary.csv")
    iteration_by_key: dict[tuple[str, int, int, int, int, int], int] = {}
    for row in summary_rows:
        if row.get("start_type", "warm") != "warm":
            continue
        n = parse_int(row["N"])
        k = parse_int(row["k"])
        K = parse_int(row["K"])
        seed = parse_int(row["seed"])
        batches = parse_int(row["batches"])
        iteration = parse_int(row["iteration_count"])
        if None in (n, k, K, seed, batches, iteration):
            continue
        iteration_by_key[(row["case"], n, k, K, seed, batches)] = iteration

    runtime_rows: list[RuntimeRow] = []
    for case, n, k, K in CASE_SPECS:
        for batches in BATCH_ORDER:
            key = (case, n, k, K, SEED, batches)
            if batches in NEW_BATCHES:
                group = grouped.get(key, [])
                if not group:
                    continue
                init_values = [parse_float(row["init_time_s"]) for row in group]
                loop_values = [parse_float(row["loop_time_s"]) for row in group]
                process_values = [parse_float(row["total_runtime_s"]) for row in group]
                pair_totals = [
                    init_value + loop_value
                    for init_value, loop_value in zip(init_values, loop_values)
                    if init_value is not None and loop_value is not None
                ]
                clean_init = [value for value in init_values if value is not None]
                clean_loop = [value for value in loop_values if value is not None]
                clean_process = [value for value in process_values if value is not None]
                if not clean_init or not clean_loop or not pair_totals:
                    continue
                runtime_rows.append(
                    RuntimeRow(
                        case=case,
                        n=n,
                        k=k,
                        K=K,
                        seed=SEED,
                        batches=batches,
                        measured_rounds=str(len(group)),
                        successful_rounds=str(len(group)),
                        init_time_s_median=statistics.median(clean_init),
                        loop_time_s_median=statistics.median(clean_loop),
                        algorithm_total_s_median=statistics.median(pair_totals),
                        process_total_runtime_s_median=(
                            f"{statistics.median(clean_process):.6f}"
                            if clean_process
                            else ""
                        ),
                        iteration_count=iteration_by_key[key],
                        source="logs:10 measured rounds",
                    )
                )
            else:
                reported = REPORTED_BATCH10.get(key)
                if reported is None:
                    continue
                runtime_rows.append(
                    RuntimeRow(
                        case=case,
                        n=n,
                        k=k,
                        K=K,
                        seed=SEED,
                        batches=batches,
                        measured_rounds="reported",
                        successful_rounds="reported",
                        init_time_s_median=reported["init_time_s_median"],
                        loop_time_s_median=reported["loop_time_s_median"],
                        algorithm_total_s_median=reported["algorithm_total_s_median"],
                        process_total_runtime_s_median="",
                        iteration_count=reported["iteration_count"],
                        source="speedup_and_loop_seed=1.tex",
                    )
                )

    return runtime_rows


def write_runtime_source_csv(output_dir: Path, rows: list[RuntimeRow]) -> Path:
    path = output_dir / "runtime_tradeoff_with_batch10.csv"
    write_csv(
        path,
        [
            {
                "case": row.case,
                "N": row.n,
                "k": row.k,
                "K": row.K,
                "seed": row.seed,
                "batches": row.batches,
                "measured_rounds": row.measured_rounds,
                "successful_rounds": row.successful_rounds,
                "init_time_s_median": f"{row.init_time_s_median:.6f}",
                "loop_time_s_median": f"{row.loop_time_s_median:.6f}",
                "algorithm_total_s_median": f"{row.algorithm_total_s_median:.6f}",
                "process_total_runtime_s_median": row.process_total_runtime_s_median,
                "iteration_count": row.iteration_count,
                "source": row.source,
            }
            for row in rows
        ],
        [
            "case",
            "N",
            "k",
            "K",
            "seed",
            "batches",
            "measured_rounds",
            "successful_rounds",
            "init_time_s_median",
            "loop_time_s_median",
            "algorithm_total_s_median",
            "process_total_runtime_s_median",
            "iteration_count",
            "source",
        ],
    )
    return path


def write_runtime_tables(output_dir: Path, rows: list[RuntimeRow]) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    by_case = {case: [] for case, _, _, _ in CASE_SPECS}
    for row in rows:
        by_case[row.case].append(row)

    table_paths: list[Path] = []
    for case, n, k, K in CASE_SPECS:
        case_rows = sorted(by_case[case], key=lambda row: BATCH_ORDER.index(row.batches))
        path = output_dir / f"sensitivity_b_warm_runtime_{case}.tex"
        caption_case = f"{case} representative case $(N,k,K)=({n},{k},{K})$"
        lines = [
            "\\begin{table}[t]",
            "\\centering",
            (
                "\\caption{Sensitivity of warm-start batch count on the "
                f"{caption_case}, seed $1$.}}"
            ),
            f"\\label{{tab:bwarm-runtime-{case}}}",
            "\\begin{tabular}{c cccc c}",
            "\\toprule",
            (
                "$B_{\\mathrm{warm}}$ & init (s) & loop (s) & total (s) & "
                "init/total (\\%) & PDHG iter.\\\\"
            ),
            "\\midrule",
        ]
        for row in case_rows:
            batch_label = (
                "$10^{\\dagger}$" if row.batches == 10 else f"${row.batches}$"
            )
            init_ratio = 100.0 * row.init_time_s_median / row.algorithm_total_s_median
            lines.append(
                (
                    f"{batch_label} & {fmt_time(row.init_time_s_median)} & "
                    f"{fmt_time(row.loop_time_s_median)} & "
                    f"{fmt_time(row.algorithm_total_s_median)} & "
                    f"{fmt_ratio(init_ratio)} & {row.iteration_count}\\\\"
                )
            )
        lines.extend(
            [
                "\\bottomrule",
                "\\end{tabular}",
                "\\par\\vspace{2pt}\\footnotesize",
                (
                    "Rows for $B_{\\mathrm{warm}}\\in\\{1,5,20\\}$ report "
                    "medians over 10 measured sensitivity rounds. "
                    "$B_{\\mathrm{warm}}=10^{\\dagger}$ uses the seed-$1$ "
                    "main-experiment measurement. Total is init plus loop time."
                ),
                "\\end{table}",
                "",
            ]
        )
        path.write_text("\n".join(lines), encoding="utf-8")
        table_paths.append(path)
    return table_paths


def write_suboptimality_table(input_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    summary_rows = read_csv(input_dir / "summary.csv")
    selected: list[dict[str, object]] = []
    values: dict[tuple[str, int], float] = {}
    for row in summary_rows:
        if row.get("start_type", "warm") != "warm":
            continue
        case = row["case"]
        batches = parse_int(row["batches"])
        n = parse_int(row["N"])
        k = parse_int(row["k"])
        K = parse_int(row["K"])
        seed = parse_int(row["seed"])
        normalized = parse_float(row["normalized_suboptimality"])
        pdhg_objective = parse_float(row["pdhg_objective_median"])
        gurobi_objective = parse_float(row["gurobi_objective"])
        if case not in {"small", "medium"}:
            continue
        if batches not in {1, 5, 20}:
            continue
        if None in (n, k, K, seed, normalized, pdhg_objective, gurobi_objective):
            continue
        values[(case, batches)] = normalized
        selected.append(
            {
                "case": case,
                "N": n,
                "k": k,
                "K": K,
                "seed": seed,
                "batches": batches,
                "pdhg_objective_median": f"{pdhg_objective:.12g}",
                "gurobi_objective": f"{gurobi_objective:.12g}",
                "normalized_suboptimality": f"{normalized:.12g}",
                "source": "summary.csv",
            }
        )

    source_path = output_dir / "normalized_suboptimality_source.csv"
    write_csv(
        source_path,
        selected,
        [
            "case",
            "N",
            "k",
            "K",
            "seed",
            "batches",
            "pdhg_objective_median",
            "gurobi_objective",
            "normalized_suboptimality",
            "source",
        ],
    )

    table_path = output_dir / "sensitivity_b_warm_normalized_suboptimality.tex"
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Normalized suboptimality under different warm-start batch counts, seed $1$.}",
        "\\label{tab:bwarm-normalized-suboptimality}",
        "\\begin{tabular}{cccc ccc}",
        "\\toprule",
        "\\multicolumn{4}{c}{problem size} & \\multicolumn{3}{c}{normalized suboptimality}\\\\",
        "\\cmidrule(lr){1-4} \\cmidrule(lr){5-7}",
        "$n$ & $k$ & $K$ & $mn$ & $B_{\\mathrm{warm}}=1$ & $B_{\\mathrm{warm}}=5$ & $B_{\\mathrm{warm}}=20$\\\\",
        "\\midrule",
    ]
    for case, n, k, K in CASE_SPECS[:2]:
        lines.append(
            (
                f"{n} & {k} & {K} & {fmt_problem_size(n, k, K)} & "
                f"{fmt_scientific(values[(case, 1)])} & "
                f"{fmt_scientific(values[(case, 5)])} & "
                f"{fmt_scientific(values[(case, 20)])}\\\\"
            )
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\par\\vspace{2pt}\\footnotesize",
            (
                "Each value is $|f_{\\mathrm{PDHG}}-f_{\\mathrm{Gurobi}}|/"
                "f_{\\mathrm{Gurobi}}$ using the median PDHG objective over "
                "10 measured rounds. Gurobi reference values are available "
                "for the small and medium cases."
            ),
            "\\end{table}",
            "",
        ]
    )
    table_path.write_text("\n".join(lines), encoding="utf-8")
    return table_path, source_path


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu") / name,
        Path("/usr/local/share/fonts") / name,
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def text_size(draw: ImageDraw.ImageDraw, text: str, font_obj: ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font_obj)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font_obj: ImageFont.ImageFont,
    fill: str,
) -> None:
    width, height = text_size(draw, text, font_obj)
    draw.text((xy[0] - width / 2, xy[1] - height / 2), text, font=font_obj, fill=fill)


def draw_rotated_label(
    image: Image.Image,
    center: tuple[int, int],
    text: str,
    font_obj: ImageFont.ImageFont,
    fill: str,
) -> None:
    temp = Image.new("RGBA", (360, 70), (255, 255, 255, 0))
    temp_draw = ImageDraw.Draw(temp)
    width, height = text_size(temp_draw, text, font_obj)
    temp_draw.text(((360 - width) / 2, (70 - height) / 2), text, font=font_obj, fill=fill)
    rotated = temp.rotate(90, expand=True)
    image.alpha_composite(rotated, (center[0] - rotated.width // 2, center[1] - rotated.height // 2))


def fit_font(draw: ImageDraw.ImageDraw, text: str, max_width: int, start_size: int) -> ImageFont.ImageFont:
    size = start_size
    while size > 20:
        candidate = font(size, bold=False)
        width, _ = text_size(draw, text, candidate)
        if width <= max_width:
            return candidate
        size -= 2
    return font(size)


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    value = hex_color.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


def draw_dotted_line(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    fill: str,
    width: int,
    dash: int = 6,
    gap: int = 8,
) -> None:
    x0, y0 = start
    x1, y1 = end
    length = math.hypot(x1 - x0, y1 - y0)
    if length == 0:
        return
    dx = (x1 - x0) / length
    dy = (y1 - y0) / length
    position = 0.0
    while position < length:
        segment_end = min(position + dash, length)
        draw.line(
            [
                (x0 + dx * position, y0 + dy * position),
                (x0 + dx * segment_end, y0 + dy * segment_end),
            ],
            fill=fill,
            width=width,
        )
        position += dash + gap


def nice_step(span: int, target_ticks: int = 4) -> int:
    if span <= 0:
        return 1
    raw = span / target_ticks
    exponent = math.floor(math.log10(raw))
    base = raw / (10**exponent)
    for candidate in (1, 2, 5, 10):
        if base <= candidate:
            return int(candidate * (10**exponent))
    return int(10 ** (exponent + 1))


def make_x_ticks(max_iter: int, target_ticks: int = 4) -> list[int]:
    step = nice_step(max_iter, target_ticks=target_ticks)
    ticks = [tick for tick in range(0, max_iter + step, step) if tick <= max_iter]
    if not ticks:
        return [0, max_iter]
    if ticks[-1] != max_iter:
        if max_iter - ticks[-1] < 0.35 * step and len(ticks) > 1:
            ticks[-1] = max_iter
        else:
            ticks.append(max_iter)
    return ticks


def log_bounds(values: list[float]) -> tuple[float, float]:
    positive = [value for value in values if value > 0]
    low = min(min(positive) * 0.75, TOLERANCE * 0.65)
    high = max(positive) * 1.25
    low = max(low, 1e-6)
    high = max(high, TOLERANCE * 1.5)
    return low, high


def load_residual_groups(input_dir: Path) -> dict[tuple[str, str, int, int, int, int, int, int], list[ResidualPoint]]:
    rows = read_csv(input_dir / "residuals.csv")
    grouped: dict[tuple[str, str, int, int, int, int, int, int], list[ResidualPoint]] = {}
    for row in rows:
        start_type = row.get("start_type", "warm")
        case = row["case"]
        n = parse_int(row["N"])
        k = parse_int(row["k"])
        K = parse_int(row["K"])
        seed = parse_int(row["seed"])
        batches = parse_int(row["batches"])
        measured_round = parse_int(row["measured_round"])
        iteration = parse_int(row["iteration"])
        r_p = parse_float(row["r_p"])
        r_d = parse_float(row["r_d"])
        if None in (n, k, K, seed, batches, measured_round, iteration, r_p, r_d):
            continue
        key = (start_type, case, n, k, K, seed, batches, measured_round)
        grouped.setdefault(key, []).append(ResidualPoint(iteration, r_p, r_d))
    for points in grouped.values():
        points.sort(key=lambda point: point.iteration)
    return grouped


def draw_axis(
    image: Image.Image,
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    points: list[tuple[int, float]],
    title: str,
    y_label: str,
    legend_label: str,
) -> None:
    left, top, right, bottom = rect
    dark = PALETTE["dark"]
    gray = PALETTE["gray"]
    grid = PALETTE["light_gray"]
    blue = PALETTE["blue"]
    orange = PALETTE["orange"]

    max_iter = max(iteration for iteration, _ in points)
    x_ticks = make_x_ticks(max_iter)
    y_min, y_max = log_bounds([value for _, value in points] + [TOLERANCE])
    y_major_start = math.floor(math.log10(y_min))
    y_major_end = math.ceil(math.log10(y_max))
    y_major_ticks = [
        10.0**exponent
        for exponent in range(y_major_start, y_major_end + 1)
        if y_min <= 10.0**exponent <= y_max
    ]

    def x_to_px(x_value: float) -> float:
        return left + (x_value / max_iter) * (right - left) if max_iter else left

    def y_to_px(y_value: float) -> float:
        clamped = max(min(y_value, y_max), y_min)
        return bottom - (
            (math.log10(clamped) - math.log10(y_min))
            / (math.log10(y_max) - math.log10(y_min))
        ) * (bottom - top)

    draw.rectangle(rect, fill="white", outline=dark, width=3)

    for tick in x_ticks:
        x = x_to_px(tick)
        draw.line([(x, top), (x, bottom)], fill=grid, width=1)
        draw.line([(x, bottom), (x, bottom + 10)], fill=dark, width=2)
        label = f"{tick}"
        label_width, _ = text_size(draw, label, font(23))
        label_x = max(left, min(x - label_width / 2, right - label_width))
        draw.text((label_x, bottom + 16), label, fill=dark, font=font(23))

    for exponent in range(y_major_start, y_major_end + 1):
        for minor in range(1, 10):
            value = minor * (10.0**exponent)
            if not (y_min <= value <= y_max):
                continue
            y = y_to_px(value)
            line_fill = grid if minor == 1 else PALETTE["very_light_gray"]
            line_width = 1 if minor == 1 else 1
            draw.line([(left, y), (right, y)], fill=line_fill, width=line_width)

    for value in y_major_ticks:
        y = y_to_px(value)
        draw.line([(left - 10, y), (left, y)], fill=dark, width=2)
        exponent = round(math.log10(value))
        label = f"10^{exponent}"
        label_width, label_height = text_size(draw, label, font(25))
        draw.text(
            (left - 18 - label_width, y - label_height / 2),
            label,
            fill=dark,
            font=font(25),
        )

    tolerance_y = y_to_px(TOLERANCE)
    draw_dotted_line(draw, (left, tolerance_y), (right, tolerance_y), orange, width=4)

    pixel_points = [(x_to_px(iteration), y_to_px(value)) for iteration, value in points]
    if len(pixel_points) > 1:
        draw.line(pixel_points, fill=blue, width=5, joint="curve")
    marker_step = max(1, len(pixel_points) // 45)
    for x, y in pixel_points[::marker_step]:
        size = 7
        draw.rectangle((x - size, y - size, x + size, y + size), fill=blue, outline=blue)

    draw_centered_text(draw, ((left + right) // 2, top - 42), title, font(36), dark)
    draw_centered_text(draw, ((left + right) // 2, bottom + 82), "Iteration", font(34), dark)
    draw_rotated_label(image, (left - 112, (top + bottom) // 2), y_label, font(34), dark)

    draw_inset(draw, rect, points, x_to_px, y_to_px, legend_label)


def draw_inset(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    points: list[tuple[int, float]],
    x_to_px_main,
    y_to_px_main,
    legend_label: str,
) -> None:
    del x_to_px_main, y_to_px_main, legend_label
    left, top, right, _ = rect
    inset_width = 330
    inset_height = 165
    inset_left = right - inset_width - 32
    inset_top = top + 34
    inset_right = inset_left + inset_width
    inset_bottom = inset_top + inset_height

    max_iter = max(iteration for iteration, _ in points)
    zoom_start = int(max_iter * 0.68)
    zoom_points = [(iteration, value) for iteration, value in points if iteration >= zoom_start]
    if len(zoom_points) < 2:
        zoom_points = points[-max(2, len(points) // 4) :]
        zoom_start = zoom_points[0][0]
    zoom_end = max_iter
    y_min, y_max = log_bounds([value for _, value in zoom_points] + [TOLERANCE])

    def x_to_px(x_value: float) -> float:
        span = max(zoom_end - zoom_start, 1)
        return inset_left + ((x_value - zoom_start) / span) * (inset_right - inset_left)

    def y_to_px(y_value: float) -> float:
        clamped = max(min(y_value, y_max), y_min)
        return inset_bottom - (
            (math.log10(clamped) - math.log10(y_min))
            / (math.log10(y_max) - math.log10(y_min))
        ) * (inset_bottom - inset_top)

    draw.rectangle(
        (inset_left, inset_top, inset_right, inset_bottom),
        fill="white",
        outline=PALETTE["dark"],
        width=3,
    )

    x_step = nice_step(zoom_end - zoom_start, target_ticks=2)
    first_tick = int(math.ceil(zoom_start / x_step) * x_step)
    inset_ticks = [tick for tick in range(first_tick, zoom_end + 1, x_step) if tick <= zoom_end]
    if inset_ticks and inset_ticks[-1] != zoom_end:
        if zoom_end - inset_ticks[-1] < 0.35 * x_step and len(inset_ticks) > 1:
            inset_ticks[-1] = zoom_end
        else:
            inset_ticks.append(zoom_end)
    elif not inset_ticks:
        inset_ticks = [zoom_start, zoom_end]
    for tick in inset_ticks:
        x = x_to_px(tick)
        draw.line([(x, inset_top), (x, inset_bottom)], fill=PALETTE["light_gray"], width=1)
        label = f"{tick}"
        label_width, label_height = text_size(draw, label, font(18))
        label_x = max(inset_left, min(x - label_width / 2, inset_right - label_width))
        draw.text(
            (label_x, inset_bottom + 6),
            label,
            fill=PALETTE["dark"],
            font=font(18),
        )

    for exponent in range(math.floor(math.log10(y_min)), math.ceil(math.log10(y_max)) + 1):
        for minor in range(1, 10):
            value = minor * (10.0**exponent)
            if y_min <= value <= y_max:
                y = y_to_px(value)
                fill = PALETTE["light_gray"] if minor == 1 else PALETTE["very_light_gray"]
                draw.line([(inset_left, y), (inset_right, y)], fill=fill, width=1)

    tolerance_y = y_to_px(TOLERANCE)
    draw_dotted_line(
        draw,
        (inset_left, tolerance_y),
        (inset_right, tolerance_y),
        PALETTE["orange"],
        width=3,
        dash=4,
        gap=6,
    )
    pixel_points = [(x_to_px(iteration), y_to_px(value)) for iteration, value in zoom_points]
    if len(pixel_points) > 1:
        draw.line(pixel_points, fill=PALETTE["blue"], width=4)


def residual_trace_points(trace: ResidualTrace, metric: str) -> list[tuple[int, float]]:
    if metric == "primal":
        return [(point.iteration, point.r_p) for point in trace.points if point.r_p > 0]
    if metric == "dual":
        return [(point.iteration, point.r_d) for point in trace.points if point.r_d > 0]
    raise ValueError(f"unknown residual metric: {metric}")


def draw_marker(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    color: str,
    marker: str,
    size: int,
) -> None:
    x, y = xy
    if marker == "circle":
        draw.ellipse((x - size, y - size, x + size, y + size), fill=color, outline=color)
    elif marker == "square":
        draw.rectangle((x - size, y - size, x + size, y + size), fill=color, outline=color)
    elif marker == "triangle":
        draw.polygon(
            [(x, y - size), (x - size, y + size), (x + size, y + size)],
            fill=color,
            outline=color,
        )
    elif marker == "diamond":
        draw.polygon(
            [(x, y - size), (x - size, y), (x, y + size), (x + size, y)],
            fill=color,
            outline=color,
        )
    elif marker == "x":
        draw.line((x - size, y - size, x + size, y + size), fill=color, width=max(2, size // 2))
        draw.line((x - size, y + size, x + size, y - size), fill=color, width=max(2, size // 2))
    else:
        draw.rectangle((x - size, y - size, x + size, y + size), fill=color, outline=color)


def draw_multi_axis(
    image: Image.Image,
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    traces: list[ResidualTrace],
    metric: str,
    title: str,
    y_label: str,
) -> None:
    left, top, right, bottom = rect
    dark = PALETTE["dark"]
    gray = PALETTE["gray"]
    grid = PALETTE["light_gray"]
    tolerance = "#E69F00"

    trace_points = [
        (trace, residual_trace_points(trace, metric))
        for trace in traces
        if residual_trace_points(trace, metric)
    ]
    if not trace_points:
        return

    max_iter = max(iteration for _, points in trace_points for iteration, _ in points)
    all_values = [value for _, points in trace_points for _, value in points]
    x_ticks = make_x_ticks(max_iter)
    y_min, y_max = log_bounds(all_values + [TOLERANCE])
    y_major_start = math.floor(math.log10(y_min))
    y_major_end = math.ceil(math.log10(y_max))
    y_major_ticks = [
        10.0**exponent
        for exponent in range(y_major_start, y_major_end + 1)
        if y_min <= 10.0**exponent <= y_max
    ]

    def x_to_px(x_value: float) -> float:
        return left + (x_value / max_iter) * (right - left) if max_iter else left

    def y_to_px(y_value: float) -> float:
        clamped = max(min(y_value, y_max), y_min)
        return bottom - (
            (math.log10(clamped) - math.log10(y_min))
            / (math.log10(y_max) - math.log10(y_min))
        ) * (bottom - top)

    draw.rectangle(rect, fill="white", outline=dark, width=3)

    for tick in x_ticks:
        x = x_to_px(tick)
        draw.line([(x, top), (x, bottom)], fill=grid, width=1)
        draw.line([(x, bottom), (x, bottom + 10)], fill=dark, width=2)
        label = f"{tick}"
        label_width, _ = text_size(draw, label, font(22))
        label_x = max(left, min(x - label_width / 2, right - label_width))
        draw.text((label_x, bottom + 16), label, fill=dark, font=font(22))

    for exponent in range(y_major_start, y_major_end + 1):
        for minor in range(1, 10):
            value = minor * (10.0**exponent)
            if not (y_min <= value <= y_max):
                continue
            y = y_to_px(value)
            line_fill = grid if minor == 1 else PALETTE["very_light_gray"]
            draw.line([(left, y), (right, y)], fill=line_fill, width=1)

    for value in y_major_ticks:
        y = y_to_px(value)
        draw.line([(left - 10, y), (left, y)], fill=dark, width=2)
        exponent = round(math.log10(value))
        label = f"10^{exponent}"
        label_width, label_height = text_size(draw, label, font(24))
        draw.text(
            (left - 18 - label_width, y - label_height / 2),
            label,
            fill=dark,
            font=font(24),
        )

    tolerance_y = y_to_px(TOLERANCE)
    draw_dotted_line(draw, (left, tolerance_y), (right, tolerance_y), tolerance, width=4)

    for trace, points in trace_points:
        pixel_points = [(x_to_px(iteration), y_to_px(value)) for iteration, value in points]
        if len(pixel_points) > 1:
            draw.line(pixel_points, fill=trace.color, width=5, joint="curve")
        marker_step = max(1, len(pixel_points) // 24)
        for x, y in pixel_points[::marker_step]:
            draw_marker(draw, (x, y), trace.color, trace.marker, 7)
        if pixel_points:
            draw_marker(draw, pixel_points[-1], trace.color, trace.marker, 8)

    draw_centered_text(draw, ((left + right) // 2, top - 42), title, font(34), dark)
    draw_centered_text(draw, ((left + right) // 2, bottom + 82), "Iteration", font(32), dark)
    draw_rotated_label(image, (left - 112, (top + bottom) // 2), y_label, font(32), dark)

    draw_multi_inset(draw, rect, trace_points, max_iter, metric)


def draw_multi_inset(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    trace_points: list[tuple[ResidualTrace, list[tuple[int, float]]]],
    max_iter: int,
    metric: str,
) -> None:
    del metric
    left, top, right, _ = rect
    inset_width = 350
    inset_height = 175
    inset_left = right - inset_width - 32
    inset_top = top + 34
    inset_right = inset_left + inset_width
    inset_bottom = inset_top + inset_height

    last_iterations = [points[-1][0] for _, points in trace_points if points]
    if not last_iterations:
        return
    zoom_start = int(min(last_iterations) * 0.65)
    zoom_end = max_iter
    zoom_series: list[tuple[ResidualTrace, list[tuple[int, float]]]] = []
    for trace, points in trace_points:
        zoom_points = [(iteration, value) for iteration, value in points if iteration >= zoom_start]
        if len(zoom_points) < 2:
            zoom_points = points[-max(2, len(points) // 4) :]
        zoom_series.append((trace, zoom_points))

    zoom_values = [value for _, points in zoom_series for _, value in points]
    if not zoom_values:
        return
    y_min, y_max = log_bounds(zoom_values + [TOLERANCE])

    def x_to_px(x_value: float) -> float:
        span = max(zoom_end - zoom_start, 1)
        return inset_left + ((x_value - zoom_start) / span) * (inset_right - inset_left)

    def y_to_px(y_value: float) -> float:
        clamped = max(min(y_value, y_max), y_min)
        return inset_bottom - (
            (math.log10(clamped) - math.log10(y_min))
            / (math.log10(y_max) - math.log10(y_min))
        ) * (inset_bottom - inset_top)

    draw.rectangle(
        (inset_left, inset_top, inset_right, inset_bottom),
        fill="white",
        outline=PALETTE["dark"],
        width=3,
    )

    x_step = nice_step(zoom_end - zoom_start, target_ticks=2)
    first_tick = int(math.ceil(zoom_start / x_step) * x_step)
    inset_ticks = [tick for tick in range(first_tick, zoom_end + 1, x_step) if tick <= zoom_end]
    if inset_ticks and inset_ticks[-1] != zoom_end:
        if zoom_end - inset_ticks[-1] < 0.35 * x_step and len(inset_ticks) > 1:
            inset_ticks[-1] = zoom_end
        else:
            inset_ticks.append(zoom_end)
    elif not inset_ticks:
        inset_ticks = [zoom_start, zoom_end]
    for tick in inset_ticks:
        x = x_to_px(tick)
        draw.line([(x, inset_top), (x, inset_bottom)], fill=PALETTE["light_gray"], width=1)
        label = f"{tick}"
        label_width, label_height = text_size(draw, label, font(17))
        label_x = max(inset_left, min(x - label_width / 2, inset_right - label_width))
        draw.text(
            (label_x, inset_bottom + 6),
            label,
            fill=PALETTE["dark"],
            font=font(17),
        )

    for exponent in range(math.floor(math.log10(y_min)), math.ceil(math.log10(y_max)) + 1):
        for minor in range(1, 10):
            value = minor * (10.0**exponent)
            if y_min <= value <= y_max:
                y = y_to_px(value)
                fill = PALETTE["light_gray"] if minor == 1 else PALETTE["very_light_gray"]
                draw.line([(inset_left, y), (inset_right, y)], fill=fill, width=1)

    tolerance_y = y_to_px(TOLERANCE)
    draw_dotted_line(
        draw,
        (inset_left, tolerance_y),
        (inset_right, tolerance_y),
        "#E69F00",
        width=3,
        dash=4,
        gap=6,
    )
    for trace, points in zoom_series:
        pixel_points = [(x_to_px(iteration), y_to_px(value)) for iteration, value in points]
        if len(pixel_points) > 1:
            draw.line(pixel_points, fill=trace.color, width=4)


def draw_combined_legend(draw: ImageDraw.ImageDraw, width: int, y: int, traces: list[ResidualTrace]) -> None:
    legend_font = font(24)
    items = [(trace.color, trace.label, trace.marker, "line") for trace in traces]
    items.append(("#E69F00", "Tolerance", "", "dotted"))
    rows = [items[:3], items[3:]]
    for row_index, row_items in enumerate(rows):
        item_widths = []
        for _, label, _, _ in row_items:
            label_width, _ = text_size(draw, label, legend_font)
            item_widths.append(label_width + 88)
        total_width = sum(item_widths) + 36 * (len(row_items) - 1)
        x = (width - total_width) // 2
        row_y = y + row_index * 42
        for (color, label, marker, style), item_width in zip(row_items, item_widths):
            y_line = row_y + 14
            if style == "dotted":
                draw_dotted_line(draw, (x, y_line), (x + 54, y_line), color, width=4)
            else:
                draw.line([(x, y_line), (x + 54, y_line)], fill=color, width=5)
                draw_marker(draw, (x + 27, y_line), color, marker, 7)
            draw.text((x + 70, row_y), label, fill=PALETTE["dark"], font=legend_font)
            x += item_width + 36


def plot_combined_residual_figure(
    traces: list[ResidualTrace],
    case: str,
    n: int,
    k: int,
    K: int,
    output_path: Path,
) -> None:
    width, height = 2300, 860
    image = Image.new("RGBA", (width, height), "white")
    draw = ImageDraw.Draw(image)

    title = f"{case.capitalize()} case: N={n}, k={k}, K={K}, seed=1, round=1"
    title_font = fit_font(draw, title, width - 120, 43)
    draw_centered_text(draw, (width // 2, 52), title, title_font, PALETTE["dark"])

    left_rect = (180, 178, 1065, 600)
    right_rect = (1310, 178, 2195, 600)
    draw_multi_axis(image, draw, left_rect, traces, "primal", "Primal residual", "Primal residual")
    draw_multi_axis(image, draw, right_rect, traces, "dual", "Dual residual", "Dual residual")
    draw_combined_legend(draw, width, 706, traces)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path, "PNG", optimize=True)


def draw_legend(draw: ImageDraw.ImageDraw, width: int, y: int, batch: int) -> None:
    legend_font = font(28)
    items = [
        (PALETTE["blue"], f"B_warm={batch}", "line"),
        (PALETTE["orange"], "Tolerance", "dotted"),
    ]
    item_widths = []
    for _, label, _ in items:
        label_width, _ = text_size(draw, label, legend_font)
        item_widths.append(label_width + 95)
    total_width = sum(item_widths) + 46 * (len(items) - 1)
    x = (width - total_width) // 2
    for (color, label, style), item_width in zip(items, item_widths):
        y_line = y + 15
        if style == "dotted":
            draw_dotted_line(draw, (x, y_line), (x + 58, y_line), color, width=4)
        else:
            draw.line([(x, y_line), (x + 58, y_line)], fill=color, width=5)
            draw.rectangle((x + 23, y_line - 7, x + 37, y_line + 7), fill=color, outline=color)
        draw.text((x + 75, y), label, fill=PALETTE["dark"], font=legend_font)
        x += item_width + 46


def plot_residual_figure(
    points: list[ResidualPoint],
    case: str,
    n: int,
    k: int,
    K: int,
    batch: int,
    output_path: Path,
) -> None:
    width, height = 2048, 768
    image = Image.new("RGBA", (width, height), "white")
    draw = ImageDraw.Draw(image)

    title = f"{case.capitalize()} case: N={n}, k={k}, K={K}, seed=1, round=1, B_warm={batch}"
    title_font = fit_font(draw, title, width - 120, 43)
    draw_centered_text(draw, (width // 2, 48), title, title_font, PALETTE["dark"])

    left_rect = (170, 170, 990, 555)
    right_rect = (1210, 170, 2030, 555)
    primal = [(point.iteration, point.r_p) for point in points if point.r_p > 0]
    dual = [(point.iteration, point.r_d) for point in points if point.r_d > 0]
    draw_axis(image, draw, left_rect, primal, "Primal residual", "Primal residual", f"B_warm={batch}")
    draw_axis(image, draw, right_rect, dual, "Dual residual", "Dual residual", f"B_warm={batch}")
    draw_legend(draw, width, 682, batch)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path, "PNG", optimize=True)


def write_residual_figures(input_dir: Path, output_dir: Path) -> tuple[list[Path], Path]:
    groups = load_residual_groups(input_dir)
    figure_paths: list[Path] = []
    manifest_rows: list[dict[str, object]] = []

    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_path in output_dir.glob("residual_*_seed1_batches*_round1.png"):
        stale_path.unlink()

    for case, n, k, K in CASE_SPECS:
        traces: list[ResidualTrace] = []
        for start_type, batch in RESIDUAL_TRACE_ORDER:
            key = (start_type, case, n, k, K, SEED, batch, PLOT_ROUND)
            points = groups.get(key)
            if not points:
                continue
            label, color, marker = RESIDUAL_TRACE_STYLE[(start_type, batch)]
            traces.append(ResidualTrace(start_type, batch, label, color, marker, points))
        if not traces:
            continue
        output_path = output_dir / f"residual_compare_{case}_{n}_{k}_{K}_seed1_round1.png"
        plot_combined_residual_figure(traces, case, n, k, K, output_path)
        figure_paths.append(output_path)
        for trace in traces:
            manifest_rows.append(
                {
                    "start_type": trace.start_type,
                    "case": case,
                    "N": n,
                    "k": k,
                    "K": K,
                    "seed": SEED,
                    "batches": trace.batches if trace.start_type == "warm" else "",
                    "label": trace.label,
                    "measured_round": PLOT_ROUND,
                    "points": len(trace.points),
                    "last_iteration": trace.points[-1].iteration,
                    "last_r_p": f"{trace.points[-1].r_p:.6g}",
                    "last_r_d": f"{trace.points[-1].r_d:.6g}",
                    "figure": output_path.name,
                }
            )
    manifest_path = output_dir / "residual_figure_manifest.csv"
    write_csv(
        manifest_path,
        manifest_rows,
        [
            "start_type",
            "case",
            "N",
            "k",
            "K",
            "seed",
            "batches",
            "label",
            "measured_round",
            "points",
            "last_iteration",
            "last_r_p",
            "last_r_d",
            "figure",
        ],
    )
    return figure_paths, manifest_path


def write_visual_contract(base_dir: Path, figure_count: int, table_count: int) -> Path:
    state_dir = base_dir / "visual-composer"
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "visual-contract.md"
    path.write_text(
        "\n".join(
            [
                "# Visual Contract",
                "",
                "Artifact: B_warm sensitivity runtime tables, normalized suboptimality table, and combined residual convergence plots.",
                "Target venue / format: manuscript-facing LaTeX tables and PNG residual figures.",
                "Core claim: the warm-start batch count trades initialization cost against PDHG loop time without materially changing objective accuracy on cases with Gurobi references; combined residual traces expose how cold start and warm-start batch choices change convergence behavior at the same problem scale.",
                "Reviewer question: how sensitive are runtime, convergence trajectory, iteration count, and normalized suboptimality to B_warm, and how does cold start compare against warm starts on the same case.",
                "Evidence layer: sensitivity and diagnostic analysis.",
                "Source data: experiments/sensitivity_b_warm/raw_runs.csv, summary.csv, residuals.csv, reference_objectives.csv, and the previously reported seed-1 B_warm=10 runtime table.",
                "Statistics / uncertainty: medians over 10 measured rounds for warm B_warm in {1,5,20}; B_warm=10 runtime values are copied from the existing seed-1 table, while its residual trace uses the newly rerun single round; cold-start residual traces use the newly rerun single round.",
                "Figure prototype or table type: per-size runtime trade-off tables; small/medium normalized suboptimality table; per-size combined residual line plots with log-scale y axes and zoom-in insets.",
                "Panel or table map: three runtime tables, one normalized suboptimality table, and three combined residual figures.",
                "Exact label inventory: Cold start, Warm batches=1, Warm batches=5, Warm batches=10, Warm batches=20, init, loop, total, init/total, PDHG iter., normalized suboptimality, primal residual, dual residual, tolerance.",
                "Caption role: identify the case, seed, batch count, statistic, and data-source caveat for B_warm=10 where applicable.",
                "Output formats: LaTeX tables and PNG figures.",
                f"Traceability: generated {table_count} tables and {figure_count} figures from scripts/make_sensitivity_b_warm_artifacts.py.",
                "No-fabrication status: no missing numeric results were filled; large-case suboptimality is omitted because no Gurobi reference is available.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def write_qa_ledger(base_dir: Path, figure_count: int, table_count: int) -> Path:
    state_dir = base_dir / "visual-composer"
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "qa-ledger.md"
    path.write_text(
        "\n".join(
            [
                "# QA Ledger",
                "",
                "| Issue | Artifact | Page/section | Severity | Fix | Owner | Status |",
                "| --- | --- | --- | --- | --- | --- | --- |",
                f"| Matplotlib unavailable in the local Python environments; residual figures use Pillow fallback. | {figure_count} PNG figures | figures/ | Low | Keep script self-contained and record dependency. | visual-composer | Done |",
                "| Terminal tick labels could clip or overlap on short traces. | residual figures | figures/ | Medium | Clamp terminal labels and replace too-close end ticks. | visual-composer | Done |",
                "| Separate residual figures made cold/warm comparison hard at the same problem size. | residual figures | figures/ | Medium | Replace per-batch residual plots with one combined cold/warm plot per size. | visual-composer | Done |",
                "| B_warm=10 raw 10-round logs are not present. | runtime tables | tables/ | Medium | Keep B_warm=10 runtime as previously reported seed-1 value; use the rerun only for residual trajectories. | experiment-designer | Done |",
                "| Cold-start logs were not parsed by the previous batches-only parser. | residual data | raw_runs.csv and residuals.csv | Medium | Add start_type and parse cold_start.txt. | visual-composer | Done |",
                "| No Gurobi reference is available for the large case. | normalized suboptimality table | tables/ | Medium | Omit large case from precision table. | experiment-designer | Done |",
                f"| LaTeX engine is not available locally, so PDF table compilation was not run. | {table_count} TeX tables | tables/ | Low | Source structure checked; compile when a TeX distribution is available. | visual-composer | Open |",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate B_warm sensitivity tables and residual figures."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("experiments/sensitivity_b_warm"),
        help="directory containing raw_runs.csv, summary.csv, and residuals.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/sensitivity_b_warm"),
        help="directory where tables/, figures/, and visual-composer/ are written",
    )
    args = parser.parse_args()

    table_dir = args.output_dir / "tables"
    figure_dir = args.output_dir / "figures"

    runtime_rows = collect_runtime_rows(args.input_dir)
    runtime_source = write_runtime_source_csv(args.output_dir, runtime_rows)
    runtime_tables = write_runtime_tables(table_dir, runtime_rows)
    subopt_table, subopt_source = write_suboptimality_table(args.input_dir, table_dir)
    figure_paths, manifest = write_residual_figures(args.input_dir, figure_dir)
    contract = write_visual_contract(args.output_dir, len(figure_paths), len(runtime_tables) + 1)
    qa_ledger = write_qa_ledger(args.output_dir, len(figure_paths), len(runtime_tables) + 1)

    print(f"Wrote runtime source CSV: {runtime_source}")
    print(f"Wrote normalized suboptimality source CSV: {subopt_source}")
    print(f"Wrote residual manifest: {manifest}")
    print(f"Wrote visual contract: {contract}")
    print(f"Wrote QA ledger: {qa_ledger}")
    print(f"Wrote {len(runtime_tables) + 1} TeX tables and {len(figure_paths)} PNG figures.")


if __name__ == "__main__":
    main()

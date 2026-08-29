# Visual Contract

Artifact: B_warm sensitivity runtime tables, normalized suboptimality table, and combined residual convergence plots.
Target venue / format: manuscript-facing LaTeX tables and PNG residual figures.
Core claim: the warm-start batch count trades initialization cost against PDHG loop time without materially changing objective accuracy on cases with Gurobi references; combined residual traces expose how cold start and warm-start batch choices change convergence behavior at the same problem scale.
Reviewer question: how sensitive are runtime, convergence trajectory, iteration count, and normalized suboptimality to B_warm, and how does cold start compare against warm starts on the same case.
Evidence layer: sensitivity and diagnostic analysis.
Source data: experiments/sensitivity_b_warm/raw_runs.csv, summary.csv, residuals.csv, reference_objectives.csv, and the previously reported seed-1 B_warm=10 runtime table.
Statistics / uncertainty: medians over 10 measured rounds for warm B_warm in {1,5,20}; B_warm=10 runtime values are copied from the existing seed-1 table, while its residual trace uses the newly rerun single round; cold-start residual traces use the newly rerun single round.
Figure prototype or table type: per-size runtime trade-off tables; small/medium normalized suboptimality table; per-size combined residual line plots with log-scale y axes and zoom-in insets.
Panel or table map: three runtime tables, one normalized suboptimality table, and three combined residual figures.
Exact label inventory: Cold start, Warm batches=1, Warm batches=5, Warm batches=10, Warm batches=20, init, loop, total, init/total, PDHG iter., normalized suboptimality, primal residual, dual residual, tolerance.
Caption role: identify the case, seed, batch count, statistic, and data-source caveat for B_warm=10 where applicable.
Output formats: LaTeX tables and PNG figures.
Traceability: generated 4 tables and 3 figures from scripts/make_sensitivity_b_warm_artifacts.py.
No-fabrication status: no missing numeric results were filled; large-case suboptimality is omitted because no Gurobi reference is available.

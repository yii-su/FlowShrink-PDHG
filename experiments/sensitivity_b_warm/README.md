# SENSITIVITY_B_WARM Experiment

Generated from `SENSITIVITY_B_WARM.md`.

## Run Command

PDHG data was collected with:

```bash
RUN_REFERENCE=0 bash scripts/run_sensitivity_b_warm.sh
```

Reference-only retry was attempted with:

```bash
RUN_PDHG=0 RUN_REFERENCE=1 bash scripts/run_sensitivity_b_warm.sh
```

Warm `B_warm=10` and cold-start residual traces were rerun for one seed-1
round per case with:

```bash
RUN_REFERENCE=0 RUN_PDHG=1 RUN_WARM_START=1 RUN_COLD_START=1 \
  BATCH_LIST=10 ROUND_LIST=1 bash scripts/run_sensitivity_b_warm.sh
```

Gurobi availability was fixed by pointing the script at the local full
installation and WLS license:

```bash
export GUROBI_HOME=/home/qidong/gurobi1300/linux64
export GRB_LICENSE_FILE=/home/qidong/gurobi1300/gurobi.lic
export PATH="${GUROBI_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${GUROBI_HOME}/lib:${LD_LIBRARY_PATH:-}"
```

The experiment runner now applies this local configuration automatically when
those variables are not already set. The WLS license requires network access to
`token.gurobi.com`; without it, Gurobi cannot fetch a token.

Current reference status:

- `small`: solved to optimality, recomputed objective `6734.9500710291995`.
- `medium`: solved to optimality, recomputed objective `14730.013317619017`.
- `large`: not run because it is expected to time out.

To refresh parsed outputs after any reference-only run:

```bash
python scripts/collect_sensitivity_b_warm.py \
  --input-dir experiments/sensitivity_b_warm/logs \
  --output-dir experiments/sensitivity_b_warm
```

## Output Files

- `logs/batches=1.txt`, `logs/batches=5.txt`, `logs/batches=20.txt`: raw warm-start PDHG logs with 10 measured rounds plus one warmup round.
- `logs/batches=10.txt`: raw warm-start PDHG log for one seed-1 residual round per case.
- `logs/cold_start.txt`: raw cold-start PDHG log for one seed-1 residual round per case.
- `logs/reference_solution.txt`: Gurobi reference attempt log.
- `raw_runs.csv`: per-run timing/objective/iteration data, including warmup rounds and `start_type`.
- `summary.csv`: measured-round medians, excluding warmup rounds, with cold-start rows separated by `start_type`.
- `residuals.csv`: residual traces for convergence behavior analysis, with cold and warm traces separated by `start_type`.
- `reference_objectives.csv`: parsed Gurobi reference status/objective data.
- `runtime_tradeoff_with_batch10.csv`: runtime-table source data. Rows for
  `B_warm` in `{1,5,20}` come from the 10 measured rounds; `B_warm=10` is
  copied from the previously reported seed-1 table for context.
- `tables/sensitivity_b_warm_runtime_{small,medium,large}.tex`: per-size
  runtime trade-off tables.
- `tables/sensitivity_b_warm_normalized_suboptimality.tex`: normalized
  suboptimality table for the small and medium cases.
- `figures/residual_compare_{small,medium,large}_*_seed1_round1.png`: three
  combined residual convergence plots. Each plot compares cold start against
  warm starts with `B_warm` in `{1,5,10,20}` for the same size.
- `figures/residual_figure_manifest.csv`: traceability manifest for the three
  combined residual plots and their individual curves.

To regenerate the tables and residual figures:

```bash
python scripts/make_sensitivity_b_warm_artifacts.py
```

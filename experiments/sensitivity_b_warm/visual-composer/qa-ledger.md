# QA Ledger

| Issue | Artifact | Page/section | Severity | Fix | Owner | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Matplotlib unavailable in the local Python environments; residual figures use Pillow fallback. | 3 PNG figures | figures/ | Low | Keep script self-contained and record dependency. | visual-composer | Done |
| Terminal tick labels could clip or overlap on short traces. | residual figures | figures/ | Medium | Clamp terminal labels and replace too-close end ticks. | visual-composer | Done |
| Separate residual figures made cold/warm comparison hard at the same problem size. | residual figures | figures/ | Medium | Replace per-batch residual plots with one combined cold/warm plot per size. | visual-composer | Done |
| B_warm=10 raw 10-round logs are not present. | runtime tables | tables/ | Medium | Keep B_warm=10 runtime as previously reported seed-1 value; use the rerun only for residual trajectories. | experiment-designer | Done |
| Cold-start logs were not parsed by the previous batches-only parser. | residual data | raw_runs.csv and residuals.csv | Medium | Add start_type and parse cold_start.txt. | visual-composer | Done |
| No Gurobi reference is available for the large case. | normalized suboptimality table | tables/ | Medium | Omit large case from precision table. | experiment-designer | Done |
| LaTeX engine is not available locally, so PDF table compilation was not run. | 4 TeX tables | tables/ | Low | Source structure checked; compile when a TeX distribution is available. | visual-composer | Open |

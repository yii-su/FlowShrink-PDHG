# Abilene distance785 求解器对比

数据来自 `experiments/abilene_6h/distance785` 中的 45 组配对日志（15 个场景 × 3 个 seed）。每个 case 每种求解器只有一次 fastcheck 运行。

## 口径

normalized suboptimality 按现有实验定义计算：`abs(f_solver - f_MOSEK) / abs(f_MOSEK)`。MOSEK 是每个 case 的 reference；此指标是目标值差异，不会单独证明候选解可行。端到端时间取各日志的 `end_to_end_time_s`，不混用 runner 外层的 `RUN_TOTAL_TIME_SEC`。热启动构造占比为 `initialization_time_s / warm end_to_end_time_s`。

## 总体结果

| 求解器 | 参考目标差异 median / max | 端到端时间中位数 / 均值 (s) | 状态 |
|---|---:|---:|---|
| MOSEK | — | 11.254 / 12.022 | 45/45 optimal，MOSEK check 通过 |
| MPAX | 4.77e-05 / 0.000155 | 29.599 / 35.607 | 45/45 status=OPTIMAL；独立交付一致性需注意下文 |
| PDHG cold | 9.05e-06 / 1.55e-05 | 15.625 / 20.335 | 42/45 收敛；3 个 tight case 达到 100,000 次上限 |
| PDHG warm | 3.53e-07 / 1.73e-06 | 12.947 / 13.845 | 45/45 收敛 |

The cold-start objective-gap statistics include only its 42 converged cases; the three unconverged objective values are excluded from the quality summary. MPAX gaps are shown for all 45 returned solutions, but its independent delivery-identity error exceeds `1e-2` in 24 cases, so those objective differences are not a stand-alone feasible-solution guarantee.

## 冷热启动

在全部 45 对中，热启动迭代数更少 37/45，对应配对中位迭代比为 0.676；端到端更快 38/45，配对中位时间比为 0.777。其中包含热启动收敛、冷启动达到上限的 3 个 tight case。
只看双方都收敛的 42 对，热启动在 34/42 对减少迭代，中位迭代减少 27.9%；端到端在 35/42 对更快，中位时间减少 19.9%。
初始化耗时为 0.184 s 中位数（0.166–0.261 s），占热启动端到端时间的中位数 1.46%、均值 1.48%。因此本目录的总体收益主要来自迭代减少和 tight case 的收敛恢复，初始化本身不是端到端耗时的主要部分。

| case | cold iter | warm iter | cold e2e (s) | warm e2e (s) | warm init (s) | 初始容量超限 |
|---|---:|---:|---:|---:|---:|---:|
| Cap-P10-A30 seed=3 | 13301 | 13901 | 15.914 | 16.398 | 0.182 | 12.77 |
| Cost-P10-A30 seed=2 | 15101 | 15401 | 17.555 | 17.881 | 0.178 | 16.38 |
| Cost-P50-A30 seed=1 | 20401 | 23001 | 21.985 | 25.012 | 0.221 | 21.59 |
| Cost-P50-A30 seed=2 | 17801 | 21701 | 19.889 | 23.145 | 0.204 | 21.69 |
| Cost-P50-A30 seed=3 | 23201 | 26501 | 24.996 | 27.675 | 0.184 | 20.99 |
| Joint-P10-A30 seed=1 | 13201 | 13401 | 15.893 | 15.669 | 0.177 | 14.87 |
| Joint-P50-A30 seed=1 | 15601 | 24801 | 17.977 | 26.116 | 0.182 | 24.44 |
| Joint-P50-A30 seed=3 | 15801 | 16801 | 17.981 | 19.346 | 0.181 | 19.76 |

有 8 个双方收敛的 case 热启动迭代更多；其中 7 个端到端也更慢。它们全部来自至少一个变化幅度为 A30 的场景。8 例初始容量超限中位数为 20.38，其他 case 为 12.85。这与十轮容量价格路由后仍留下较大拥塞、PDHG 后续要花更多迭代修正的解释一致；日志支持相关性，但不足以证明它是唯一原因。

## 未收敛与质量限制

cold 的 3 个失败均为 `deadline_tight`。每例运行到 100,000 次迭代仍有 primal/dual residual，高于 `1e-2`；其日志退出码为 0 但 `converged=False`，因此不能把进程成功退出视为求解成功。seed=1 的末次 residual 为 `2.411e-2` / `2.110e-2`，目标相对 MOSEK 的差异为约 `5.05e-4`。

同三例的 warm 均在 5,801 次迭代收敛。每个 warm log 标记 7,344 个 deadline-feasible batch、2,146 个 deadline-exceeded batch（topologically unreachable 为 0）。当前初始化代码用 APSP 识别期限内不可达商品并初始化其对偶证书；seed=1 首轮 warm residual 为 `4.457e+1` / `5.979`，cold 为 `2.127e+2` / `4.479e+2`。这说明 warm 的优势与不可达商品相关的对偶初始化相吻合。

MPAX 的日志状态为 45/45 `OPTIMAL`，但代码中的 `Correctness check: PASS` 仅依据该状态，不会核验已注释掉的可行性误差门槛。日志独立报告的 delivery-identity error 中位数为 0.0102、最大值为 0.02338，其中 24/45 超过 `1e-2`。其目标差异中位数 / 最大值为 4.77e-05 / 0.000155；应将目标接近与原始约束可行性分开解读。

## 解读

warm 在 45/45 个配对 case 上比 MPAX 端到端更快，配对中位时间比为 0.410（约 2.44×）。MOSEK 在 26/45 个配对上比 warm 快；warm/MOSEK 配对中位时间比为 1.168。warm 与 cold 的差异见上节。MOSEK 的中位端到端时间为 11.254 s，略短于 warm；MOSEK 在 CPU，PDHG/MPAX 在 GPU，跨硬件时间是本批日志的实测比较。所有结果是单次 fastcheck，适合报告本轮观测，不等同于重复运行后的稳定性能估计。

逐 case 的目标值、归一化差异、收敛状态、迭代数、端到端时间、初始化耗时和 MPAX 独立可行性指标见同目录 `comparison.csv`。

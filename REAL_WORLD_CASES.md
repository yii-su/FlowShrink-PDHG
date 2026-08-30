# 针对真实世界数据集的补充实验

## 数据位置

- `data/sndlib-abilene.txt`
- `data/sndlib-germany50.txt`
- `data/sndlib-newyork.txt`

## 数据内容

- SNDlib native 文件包含网络拓扑、OD、capacity、cost 等字段。本次补充实验只使用 `NODES` 与 `LINKS` 的图拓扑。
- SNDlib 原始 `DEMANDS`、link capacity、routing cost、module cost 等数值字段全部忽略。OD、cost、capacity、demand 与 commodity weight 使用统一 protocol 生成。

## 统一生成 protocol

Protocol 名称：`sndlib_topology_only_v1`

1. 解析 SNDlib native 文件中的 `NODES` 和 `LINKS`。节点按文件出现顺序映射为 `0..N-1`。
2. 每条 SNDlib 物理 link 生成两个有向 arc：`u -> v` 和 `v -> u`。反向 arc 与正向 arc 共享同一个生成出来的物理 link cost。
3. Edge cost 使用 `FlowShrink/utils.py` 中 synthetic KNN 图的同类对数均匀生成方式：`log_uniform[0.5, 5.0]`，由 `seed` 控制。
4. OD/source-sink 生成只依赖拓扑。默认使用所有可达 ordered OD pairs；如果指定 `num_commodities=K`，则从可达 ordered OD pairs 中按 `seed` 抽样，`K` 超过可达 pair 数时允许有放回抽样。
5. Commodity demand 使用 `U[1.0, 10.0]`，由同一个 `seed` 控制。
6. Edge capacity 使用现有 synthetic protocol：`FlowShrink.utils.generate_capacity_constraints(A, commodities, 1.0, 5.0, strategy="uniform", seed=seed)`。
7. Commodity weight 使用 `FlowShrink.utils.generate_weight(K, dimtype="vector", seed=seed)`。PDHG 与 MPAX 在数据创建函数中乘以 `scale`；Gurobi 保持未缩放 weight，并在 solver 调用处通过 `w_scale=scale` 与现有 synthetic 路径一致。
8. 推荐实验 seeds 与合成图保持一致：`seed in {1, 2, 3}`。Warm start 默认 `batches=10`。

默认 all-pairs commodity 下的规模：

| case | physical links | directed arcs | default commodities |
| --- | ---: | ---: | ---: |
| `sndlib-abilene` | 15 | 30 | 132 |
| `sndlib-germany50` | 88 | 176 | 2450 |
| `sndlib-newyork` | 49 | 98 | 240 |

## 数据创建函数

共享实现：

- `FlowShrink/sndlib_topology.py`
  - `read_sndlib_topology(path)`
  - `generate_topology_commodities(...)`
  - `create_sndlib_mcnf_instance(...)`
  - `save_sndlib_mcnf_instance(output_path, instance)`

Solver 入口：

- PDHG warm/cold start：`PDHG/rapdhg_warm_start.py::MCNFPDHGWARMSTART.create_data_from_sndlib(...)`
- MPAX GPU baseline：`MPAX/mcnf_mpax_solver.py::MPAXSolver.create_data_from_sndlib(...)`
- Gurobi reference：`PDHG/gurobi_main.py::create_data_from_sndlib(...)`

## 生成 solver-ready npz

可选地将 native topology 物化为现有 `.npz` schema：

```bash
python scripts/convert_sndlib_topologies.py --seed 1
python scripts/convert_sndlib_topologies.py --seed 1 --num-commodities 100
```

输出文件示例：

```text
data/sndlib-abilene_mcnf_seed1_allpairs.npz
data/sndlib-germany50_mcnf_seed1_allpairs.npz
data/sndlib-newyork_mcnf_seed1_allpairs.npz
```

## 运行入口

直接使用 SNDlib native topology：

```bash
python PDHG/main.py --sndlib data/sndlib-abilene.txt --seed 1 --warm-start true --batches 10
python PDHG/main.py --sndlib data/sndlib-abilene.txt --seed 1 --no-warm-start
python MPAX/main.py --sndlib data/sndlib-abilene.txt --seed 1
python PDHG/gurobi_main.py --sndlib data/sndlib-abilene.txt --seed 1 --quiet
```

使用已物化 `.npz`：

```bash
python PDHG/main.py --data data/sndlib-abilene_mcnf_seed1_allpairs.npz --warm-start true --batches 10
python MPAX/main.py --data data/sndlib-abilene_mcnf_seed1_allpairs.npz
python PDHG/gurobi_main.py --data data/sndlib-abilene_mcnf_seed1_allpairs.npz --quiet
```

## 实验计划
### 前期测试
目标是先确认真实拓扑生成 protocol 与 solver 入口都可用，再用小规模 commodity 设置判断 `batches=10` 在真实拓扑上是否值得进入正式实验。前期测试只使用 `seed=1`，不做 `batches` sweep，不使用 all-pairs commodity。

#### Case 设置

| case | input | nodes / `--sndlib-commodities` | physical links | directed arcs | seed | warm-start batches |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `sndlib-abilene` | `data/sndlib-abilene.txt` | 12 | 15 | 30 | 1 | 10 |
| `sndlib-germany50` | `data/sndlib-germany50.txt` | 50 | 88 | 176 | 1 | 10 |
| `sndlib-newyork` | `data/sndlib-newyork.txt` | 16 | 49 | 98 | 1 | 10 |

#### 协议有效性检查

在正式跑 solver 前，先由脚本生成一次 `sndlib_topology_only_v1` 实例并记录 `protocol_validation.csv`。每个 case 必须检查：

- `metadata_json["generation_protocol"] == "sndlib_topology_only_v1"`，且 `num_nodes`、`num_physical_links`、`num_directed_edges` 与上表一致。
- 只使用 `NODES` 与 `LINKS` 构图；`metadata_json["ignored_native_fields"]` 中列出的 SNDlib 原始 demand、capacity、cost 字段不进入 solver-ready 数组。
- 双向化后 `edge_src/edge_dst/edge_cost/edge_capacity` 长度均等于 `2 * physical_links`，无 self-loop，节点编号均在 `[0, N)` 内。
- 每条物理 link 的 forward / reverse arc 共享同一个 `edge_cost`，`edge_capacity > 0`，`edge_cost > 0`。
- `commodity_src`、`commodity_dst`、`commodity_demand`、`commodity_weight` 长度均等于 `--sndlib-commodities`；所有 commodity 满足 `src != dst`、OD 可达、`demand > 0`、`weight > 0`。
- 同一 `path + seed + --sndlib-commodities` 重复生成两次，`edge_cost`、`edge_capacity`、`commodity_src/dst/demand/weight` 完全一致。

任何一项失败时停止后续 solver 实验，并把失败 case 与失败字段写入 `protocol_validation.csv`。

#### 执行流程

使用 conda 环境 `pdpd`，默认参数与 synthetic sensitivity 保持一致：`--scale 300.0 --dtype float64 --device cuda:0 --abs-res`。

1. 跑通性检查：每个 case 各运行 1 次 cold start 和 1 次 warm start，确认 `PDHG/main.py` 能正常结束并输出 objective、iteration、loop time。该阶段可标记为 `round=smoke`，不进入统计表。
2. Gurobi reference：每个 case 用同一生成设置运行 1 次 `PDHG/gurobi_main.py --mode penalty --quiet`。若 license、网络或运行时间限制导致失败，记录失败原因；该 case 的 normalized suboptimality 留空，不阻塞 PDHG runtime 统计。
3. 统计轮次：cold start 与 warm start 各运行 5 个 measured rounds，记为 `round=1..5`。warm start 固定 `--warm-start true --batches 10`，cold start 固定 `--no-warm-start`。
4. 统计完成后运行 parser，生成 CSV source files 与 TeX 表。目标函数值只取 `round=1` 的 PDHG objective；runtime 与 iteration 取 5 个 measured rounds 的中位数。

单次实验命令模板：

```bash
python PDHG/main.py \
  --sndlib data/sndlib-germany50.txt \
  --sndlib-commodities 50 \
  --seed 1 \
  --scale 300.0 \
  --dtype float64 \
  --device cuda:0 \
  --abs-res \
  --warm-start true \
  --batches 10

python PDHG/main.py \
  --sndlib data/sndlib-germany50.txt \
  --sndlib-commodities 50 \
  --seed 1 \
  --scale 300.0 \
  --dtype float64 \
  --device cuda:0 \
  --abs-res \
  --no-warm-start

python PDHG/gurobi_main.py \
  --sndlib data/sndlib-germany50.txt \
  --sndlib-commodities 50 \
  --seed 1 \
  --scale 300.0 \
  --mode penalty \
  --quiet
```

#### 脚本与输出目录

新建真实拓扑前期测试专用脚本，避免与 `sensitivity_b_warm` 的 synthetic case parser 混用：

- `scripts/run_sndlib_pretest.sh`：负责 conda 激活、Gurobi 本机环境配置、协议检查、smoke runs、reference runs、5-round PDHG runs。
- `scripts/collect_sndlib_pretest.py`：解析日志并生成 `protocol_validation.csv`、`raw_runs.csv`、`reference_objectives.csv`、`summary.csv`。
- `scripts/make_sndlib_pretest_artifacts.py`：从 CSV 生成 TeX 表；如果实现简单，也可以并入 `collect_sndlib_pretest.py`。

输出目录：

```text
experiments/sndlib_pretest/
  logs/
  tables/
  protocol_validation.csv
  raw_runs.csv
  reference_objectives.csv
  summary.csv
```

建议一键运行命令：

```bash
bash scripts/run_sndlib_pretest.sh
```

#### 日志格式

每个 round 前后必须写明显分隔符，并在分隔符中完整记录配置。推荐格式：

```text
========== BEGIN sndlib_pretest instance=sndlib-germany50 path=data/sndlib-germany50.txt commodities=50 seed=1 start_type=warm batches=10 round=1 timestamp=... ==========
...
RUN_TOTAL_TIME_SEC: ...
RUN_EXIT_STATUS: 0
========== END sndlib_pretest instance=sndlib-germany50 commodities=50 seed=1 start_type=warm batches=10 round=1 status=0 timestamp=... ==========
```

Reference 日志推荐格式：

```text
========== BEGIN sndlib_reference instance=sndlib-germany50 path=data/sndlib-germany50.txt commodities=50 seed=1 timestamp=... ==========
...
REFERENCE_TOTAL_TIME_SEC: ...
REFERENCE_EXIT_STATUS: 0
========== END sndlib_reference instance=sndlib-germany50 commodities=50 seed=1 status=0 timestamp=... ==========
```

日志文件命名：

- `experiments/sndlib_pretest/logs/pdhg-warm-start-pretest-sndlib-abilene-seed=1-batches=10.txt`
- `experiments/sndlib_pretest/logs/pdhg-cold-start-pretest-sndlib-abilene-seed=1.txt`
- `experiments/sndlib_pretest/logs/gurobi-pretest-sndlib-abilene-seed=1.txt`

#### 指标解析口径

- `init_time_s`：warm start 从 `FlowShrink/shortest_paths_gpu.py` 输出的 `累计总时间: ... (...) s` 读取；cold start 不运行 warm initialization，记为 `0.0`。
- `loop_time_s`：从 `PDHG total time: ... s` 读取。
- `algorithm_total_time_s`：用于论文表格的 runtime，定义为 `init_time_s + loop_time_s`。
- `process_total_time_s`：从脚本外层 `RUN_TOTAL_TIME_SEC` 读取，只用于检查进程启动、编译和 I/O 开销，不作为主表 runtime。
- `iteration_count`：优先读取 `Converged at iter ...`；若达到最大迭代，则读取最后一条 `Iter ...` 并标记 `max_iterations_reached=true`。
- `pdhg_objective_round1`：读取 `round=1` 的 `PDHG objective`。
- `gurobi_objective`：优先使用 `Gurobi recomputed objective`，缺失时使用 `Gurobi objective`。
- `normalized_suboptimality`：`abs(pdhg_objective_round1 - gurobi_objective) / abs(gurobi_objective)`；reference 缺失或 `gurobi_objective=0` 时留空。

`summary.csv` 至少包含以下列：

| column | meaning |
| --- | --- |
| `instance` | `sndlib-abilene` / `sndlib-germany50` / `sndlib-newyork` |
| `path` | SNDlib native file |
| `nodes` | node count |
| `directed_arcs` | bidirected arc count |
| `commodities` | generated commodity count |
| `seed` | fixed to `1` in pretest |
| `start_type` | `cold` or `warm` |
| `batches` | `0` for cold, `10` for warm |
| `measured_rounds` | expected `5` |
| `successful_rounds` | number of exit-status-0 rounds |
| `converged_rounds` | number of rounds reaching tolerance |
| `init_time_s_median` | median over measured rounds |
| `loop_time_s_median` | median over measured rounds |
| `algorithm_total_time_s_median` | median of `init + loop` over measured rounds |
| `process_total_time_s_median` | median outer process wall time, for audit only |
| `iteration_count_median` | median over measured rounds |
| `pdhg_objective_round1` | objective from measured `round=1` |
| `gurobi_objective` | reference objective if available |
| `normalized_suboptimality` | computed only when reference exists |
| `gurobi_status` | `optimal` or failure status/error |

#### TeX 表格

输出一张前期测试总表：`experiments/sndlib_pretest/tables/sndlib_pretest_summary.tex`。表格按 case 分组，每个 case 两行：cold start 与 warm start。

| Case | \|V\| | \|E\| | K | Start | `B_warm` | Init (s) | Loop (s) | Total (s) | Iter. | Obj. round 1 | Gurobi obj. | Norm. subopt. | Conv. |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sndlib-abilene` | 12 | 30 | 12 | cold | 0 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD/5 |
| `sndlib-abilene` | 12 | 30 | 12 | warm | 10 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD/5 |

若版面过宽，可拆成两张表：

- runtime / convergence 表：`Case, |V|, |E|, K, Start, B_warm, Init, Loop, Total, Iter., Conv.`
- objective sanity 表：`Case, Start, Obj. round 1, Gurobi obj., Norm. subopt., Gurobi status`

#### 通过与推进标准

- 协议检查必须全通过，否则先修复 `FlowShrink/sndlib_topology.py` 或转换 protocol，不进入正式真实拓扑实验。
- 每个 case 的 cold start 和 warm start 都应完成 `5/5` measured rounds；不足 `5/5` 时在表中保留该 case，但不作为主结论。
- `batches=10` 的有效性按 case 判断：warm start 的 `loop_time_s_median` 和 `iteration_count_median` 应低于 cold start，且 `algorithm_total_time_s_median` 也低于 cold start。若只降低 loop / iteration 但 `init` 抵消了总时间收益，则该 case 只能作为机制现象，不作为 runtime speedup 主证据。
- normalized suboptimality 只作为精度 sanity check；如果 Gurobi reference 缺失，该 case 仍可用于 runtime / iteration 前期判断，但不能用于 objective accuracy 结论。
- 只有当至少两个 case 满足协议有效、PDHG 运行稳定、且 warm start 在 `algorithm_total_time_s_median` 上优于 cold start，才进入下一阶段真实拓扑正式实验；否则先回到 warm-start 初始化或 `batches` 设置诊断。

### 正式实验
整体要求与前期测试一致，不同点如下。注意下文的环境 notice，必要时需提权运行。

#### 对比 solver

- 正式实验必须包含 PDHG warm-start、PDHG cold-start 和 MPAX 三组结果。PDHG 和 Gurobi 继续使用 `pdpd` 环境，MPAX 使用 `mpax_env`。
- 各 solver 只在其适配的 conda 环境中运行，CUDA 探针、Gurobi 授权检查、`PDHG/main.py --device cuda:0` 以及 `PDHG/gurobi_main.py` 参考解检查都应优先在显式提权会话中执行。
- 需要 shell 脚本统一完成多轮实验执行、环境切换、日志收集和 parser 调用。正式实验建议新增 `scripts/run_sndlib_formal.sh`、`scripts/collect_sndlib_formal.py`，输出目录沿用 `experiments/sndlib_formal/` 风格。
- Gurobi reference 不再作为正式实验主流程单独重跑；仅沿用前期测试中已经得到的 reference 结果。若某个 seed 没有可用 reference，则对应 normalized suboptimality 留空，不阻塞 runtime 统计。

#### 执行流程

1. 对 `seed in {1, 2, 3}` 分别运行；三类 case 仍使用 `--sndlib-commodities` 等于节点数的设置，即 `sndlib-abilene=12`、`sndlib-germany50=50`、`sndlib-newyork=16`。
2. PDHG 采用 1 轮 warm-up round（不记录）和 10 轮 measured round（记录），记为 `round=1..10`。warm start 固定 `--warm-start true --batches 10`，cold start 固定 `--no-warm-start`。
3. MPAX 也按相同的 seed 和 round 数执行，至少保留 1 轮 warm-up round（不记录）和 10 轮 measured round（记录），以便和 PDHG 在同一 seed 上横向对比。
4. 统计口径与前期测试一致：runtime 和 iteration 取 measured rounds 的中位数，PDHG objective 只取 `round=1`；若 reference 可用，再计算 warm-start PDHG、cold-start PDHG 和 MPAX 的 normalized suboptimality。

#### 日志格式

对于 MPAX，要求每个 round 前后必须写明显分隔符，并在分隔符中完整记录配置。推荐格式：

```text
========== BEGIN sndlib_mpax_formal case=sndlib-germany50 path=data/sndlib-germany50.txt commodities=50 seed=1 phase=measured round=1 timestamp=... ==========
...
RUN_TOTAL_TIME_SEC: ...
RUN_EXIT_STATUS: 0
========== END sndlib_mpax_formal case=sndlib-germany50 path=data/sndlib-germany50.txt commodities=50 seed=1 phase=measured round=1 status=0 timestamp=... ==========
```

PDHG 的分隔符格式见上文，在分隔符中以 `sndlib_pdhg_formal` 代替 `sndlib_pretest`，并保留 `start_type=warm/cold`、`batches=10/0`、`phase=measured`、`round=1..10` 等字段。

#### 输出 latex 表格与参考格式

- runtime与iteration的统计，按 seed 输出三张主表：`real_world_speedup_and_loop_seed=1.tex`、`real_world_speedup_and_loop_seed=2.tex`、`real_world_speedup_and_loop_seed=3.tex`。每张表都使用真实拓扑的 3 个 instance 作为行：`sndlib-abilene`、`sndlib-germany50`、`sndlib-newyork`。
- 主表第一列改为 `instance`，随后保留 `|V|`、`|E|`、`K` 三个规模列；其余列沿用现有 synthetic 表的列序和小数位数：`init`、`loop`、`total`、`ratio(%)`、`cold`、`MPAX`、`vs cold`、`vs MPAX`、`warm`、`cold`、`saved(%)`。
- 精度sanity的统计，单独输出一张表 `real_world_normalized_suboptimality.tex`；该表保留 warm-start PDHG、cold-start PDHG 和 MPAX 三列，只填有 reference 的 seed / case，其余位置留空或写 `TBD`，不要把缺 reference 的值硬补成 0。表中填写worst case over all seeds，表明不同seed下normalized suboptimality的上限。
- 版面若过宽，可把 seed-specific runtime / speedup 表和精度 sanity 表拆开，但不要把三类 solver 的 runtime 结论和 reference sanity 混在同一张表里。

#### 脚本与输出目录

- `experiments/sndlib_formal/`
  - `logs/`
  - `tables/`
  - `protocol_validation.csv`
  - `raw_runs.csv`
  - `summary.csv`
  - `reference_objectives.csv`（可选，只有 reference 可用时写入）
- 无需配套运行图

## GPU 复测结论（2026-08-30）
本次在显式提权会话下完成了 GPU 复测，`torch.cuda.is_available()` 为 `True`，Gurobi 的 WLS academic license 也可以通过 `gurobi.Env().start()` 正常完成认证。以 `seed=1`、`batches=10`、5 个 measured rounds 的中位数来看，warm start 在三个 case 上都带来稳定加速，且没有明显精度代价。

| Case | Cold total (s) | Warm total (s) | Gain | Cold iter. | Warm iter. | Gurobi status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `sndlib-abilene` | 2.7228 | 2.4321 | 10.7% | 1300 | 1100 | optimal |
| `sndlib-germany50` | 3.1895 | 2.9677 | 7.0% | 2000 | 1900 | optimal |
| `sndlib-newyork` | 2.2643 | 2.0273 | 10.5% | 800 | 500 | optimal |

对应的 normalized suboptimality 仍然很小，分别约为 `1.75e-4`、`1.06e-3`、`7.87e-5`。结论是：当前 `batches=10` 的 warm start 可以作为真实拓扑前期测试的默认配置。

## 环境 Notice
本仓库当前这台机器的 GPU / CUDA / Gurobi 可用性需要区分普通会话和显式提权会话。

- 普通会话下，`nvidia-smi` 可能报 `GPU access blocked by the operating system`，`torch.cuda.is_available()` 也可能返回 `False`。
- 在显式提权会话下，可以看到 `NVIDIA GeForce RTX 4090`，`torch` 版本为 `2.5.1+cu121`，`torch.cuda.is_available()` 为 `True`。
- Gurobi 的 license / auth token 验证也应在显式提权会话中执行；否则可能卡在 `Could not resolve host: token.gurobi.com`。
- 因此，复现实验时凡是涉及 `nvidia-smi`、CUDA 探针、`PDHG/main.py --device cuda:0`，以及 `PDHG/gurobi_main.py` 参考解检查，都应优先使用显式提权会话。

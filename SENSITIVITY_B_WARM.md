# 针对B_warm（batches）参数的敏感性实验
对3个网络规模的代表性case取不同的batches参数，比较结果。使用conda环境pdpd

## 指标内容：
三个case的：
1. warm start construction time（init）
2. PDHG loop time（loop）
3. total runtime（total）
4. PDHG iteration count
5. convergence behavior
6. normalized suboptimality

## 实验方法
- 针对batches in {1，5，20}进行实验，每个batch运行三个数据选点（见下文），共计9个case
- 每个数据选点运行11个round，第一个round为warm up round，数据不记录；随后10个round为measured round，记录运行log到文件。你需要写shell脚本完成实验运行，单次实验运行文件为PDHG/main.py
- 为方便区分各个round的log区域，需要在各个round开头和结尾各自打印明显的分隔符，并注明：N k K seed measured_round的值。
    - log文件名示例：batches=5.txt，同一个batches下，small、medium和large case的运行log均记录于此，方便后续数据分析
- 对于6，参考答案由求解器Gurobi给出。运行PDHG/gurobi_main.py选择对应的参数，即可获得参考答案。对3个size，各运行1次即可
    - log文件名示例：reference_solution.txt，三个size均写入同一个文件

## 数据选点
seed固定取1
- small case：N=200 k=10 K=200 seed=1
- medium case：N=500 k=20 K=500 seed=1
- large case：N=1000 k=20 K=1000 seed=1

## Gurobi可用性与参考解运行记录（2026-08-29）

### 环境检查
- 当前Python：`/home/qidong/anaconda3/envs/pdpd/bin/python`
- Python版本：`Python 3.12.13`
- `gurobipy`版本：`13.0.0`
- 完整Gurobi安装路径：`/home/qidong/gurobi1300/linux64`
- 有效license路径：`/home/qidong/gurobi1300/gurobi.lic`
- 未显式设置`GRB_LICENSE_FILE`时，`gurobipy`会使用wheel自带的size-limited license，因此项目small case会报：

```text
gurobipy._exception.GurobiError: Model too large for size-limited license
```

- 显式设置`GRB_LICENSE_FILE=/home/qidong/gurobi1300/gurobi.lic`后，Gurobi识别为WLS academic license，并可正常求解极小LP。
- WLS license需要联网访问`token.gurobi.com`获取token；在无网络沙箱内会报：

```text
gurobipy._exception.GurobiError: Could not resolve host: token.gurobi.com
```

- `gurobi_cl`不在默认`PATH`中，且直接调用会缺少`libgurobi130.so`；设置以下环境变量后命令行工具正常：

```bash
export GUROBI_HOME=/home/qidong/gurobi1300/linux64
export GRB_LICENSE_FILE=/home/qidong/gurobi1300/gurobi.lic
export PATH="${GUROBI_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${GUROBI_HOME}/lib:${LD_LIBRARY_PATH:-}"
```

已在`scripts/run_sensitivity_b_warm.sh`中加入本机Gurobi环境自动配置；如外部已设置`GRB_LICENSE_FILE`或`GUROBI_HOME`，脚本不会覆盖。

### 参考解运行
按要求未运行large case。使用修复后的Gurobi环境运行small和medium case：

```bash
RUN_PDHG=0 RUN_REFERENCE=1 CASE_LIST="small:200:10:200 medium:500:20:500" bash scripts/run_sensitivity_b_warm.sh
```

small case已获得Gurobi参考解：

```text
case=small N=200 k=10 K=200 seed=1
vertices=200, neighbors=10, arcs(edges)=2000, commodities=200, seed=1, scale=300.0, mode=penalty
Gurobi status: optimal
Gurobi total time: 17.091869831085205
Gurobi objective: 6734.950071030064
Gurobi recomputed objective: 6734.9500710291995
REFERENCE_TOTAL_TIME_SEC: 19.269452
REFERENCE_EXIT_STATUS: 0
```

medium case已完整跑完并获得参考解：

```text
case=medium N=500 k=20 K=500 seed=1
Gurobi status: optimal
Gurobi total time: 1721.8003239631653
Gurobi objective: 14730.013317614794
Gurobi recomputed objective: 14730.013317619017
REFERENCE_TOTAL_TIME_SEC: 1733.733441
REFERENCE_EXIT_STATUS: 0
```

large case按要求跳过，避免超时。

### 记录文件
- 原始参考解日志：`experiments/sensitivity_b_warm/logs/reference_solution.txt`
- 解析后的参考解状态：`experiments/sensitivity_b_warm/reference_objectives.csv`
- 重新汇总命令：

```bash
python scripts/collect_sensitivity_b_warm.py \
  --input-dir experiments/sensitivity_b_warm/logs \
  --output-dir experiments/sensitivity_b_warm
```

当前`summary.csv`已填入small和medium case的`gurobi_objective`与`normalized_suboptimality`；large仍为空。

## 指标的数据处理
- 对于指标内容1-3，需要对10个measured round取用时中位数；对于4，iteration count对于同一个case各个round是一致的，仅取measured round=1即可
    - 输出：tex表格，格式参考speedup_and_loop_seed=1.tex（batches=10）
    - 对比时，包含batches in {1,5,10,20}，目的是说明init与loop时间开销的trade-off，连带batches=10的趋势更直观。共计3张表，对相同size的case对比不同batches的效果
- 对于5，convergence behavior需要分析log中primal与dual的residual-iteration情况。使用Python画图对比。
    - 原始画图py文件已丢失，此处给出根目录下参考图，需要保证风格（字体、图例，纵坐标log scale，且有接近收敛时的zoom-in小图）一致
    - 参考图（batches=10，不属于此次batches选点范围）：residual_medium_500_20_500_seed1_round1.png
    - 更新输出：画图python脚本与残差下降图，共计3张图。每个size一张图，将cold start与warm start的不同batches放在同一个图中比较。
    - residual对比包含：cold start，以及warm start的`batches in {1,5,10,20}`；其中`batches=10`和cold start只补跑`seed=1, measured_round=1`的一轮残差轨迹，不替换runtime中位数统计。
- 对于6，normalized suboptimality计算公式：abs(PDHG答案-Gurobi答案)/Gurobi答案
    - 现有normalized_suboptimality.tex是batches=10的数据，两个N=1000的case均超时
    - 输出：tex表格，仅计算small和medium两个size的normalized suboptimality。表头不再是worst case over all seeds，因为不涉及跨seed比较。共计1张表
    - 对比时，包含batches in {1,5,20}。这里不对比batches=10，是因为already reported elsewhere。目的是说明batches不会显著影响精度

## Cold start与B_warm=10残差补跑记录（2026-08-29）

为补齐同一size下cold start和不同warm-start batches的残差下降轨迹，额外补跑以下单轮实验：

```bash
RUN_REFERENCE=0 RUN_PDHG=1 RUN_WARM_START=1 RUN_COLD_START=1 \
  BATCH_LIST=10 ROUND_LIST=1 bash scripts/run_sensitivity_b_warm.sh
```

补跑范围：
- warm start：`batches=10, seed=1, measured_round=1`，覆盖small、medium、large三个case。
- cold start：`seed=1, measured_round=1`，覆盖small、medium、large三个case。

新增与更新的记录文件：
- `experiments/sensitivity_b_warm/logs/batches=10.txt`
- `experiments/sensitivity_b_warm/logs/cold_start.txt`
- `experiments/sensitivity_b_warm/raw_runs.csv`
- `experiments/sensitivity_b_warm/residuals.csv`
- `experiments/sensitivity_b_warm/summary.csv`
- `experiments/sensitivity_b_warm/figures/residual_figure_manifest.csv`

补跑后残差图改为按size合并：
- `experiments/sensitivity_b_warm/figures/residual_compare_small_200_10_200_seed1_round1.png`
- `experiments/sensitivity_b_warm/figures/residual_compare_medium_500_20_500_seed1_round1.png`
- `experiments/sensitivity_b_warm/figures/residual_compare_large_1000_20_1000_seed1_round1.png`

合并图中每张图包含两个panel：primal residual和dual residual；纵坐标为log scale，包含收敛阈值线和接近收敛区域的zoom-in小图。

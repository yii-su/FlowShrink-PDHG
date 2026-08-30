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
- 指定生成商品数--sndlib-commodities为各自node数量（abilene=12，germany50=50，newyork=16）
- 为cold start、warm start各自运行5次，seed=1，取运行时间中位数，并收集迭代次数。验证batches=10的效果
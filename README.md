# FlowShrink-PDHG

通过缩域加速 PDHG 在网络流或 MCNF 问题上的求解

---

## MCNF 问题描述

这里仅考虑原始的 MCNF 模型，不存在“异构流量”的存在，同时，为了避免问题退化为整数规划，这里仅考虑流量可分割为小数的情况。

### 数学模型

#### 1. 集合与参数 (Givens)

*   $G = (V, E)$：一个有向图，$V$ 是节点集合，$E$ 是有向边（弧）的集合。
*   $K$：商品（commodities）的集合。
*   对于每种商品 $k ∈ K$:
    *   $s_k ∈ V$：商品 $k$ 的源点。
    *   $t_k ∈ V$：商品 $k$ 的汇点。
    *   $d_k > 0$：商品 $k$ 的需求量。
*   对于每条边 $(i, j) ∈ E$:
    *   $u_{ij} ≥ 0$：边 $(i, j)$ 的总容量（所有商品共享）。
    *   $c_{ij}^k ≥ 0$：在边 $(i, j)$ 上运输一单位商品 $k$ 的成本。

#### 2. 决策变量 (Variables)

*   $x_{ij}^k$：表示在边 $(i, j)$ 上流动的商品 $k$ 的流量。

#### 3. 线性规划模型

**目标函数 (Objective Function):**

最小化总运输成本

$$
\text{Minimize} \quad Z = \sum_{k \in K} \sum_{(i, j) \in E} c_{ij}^k x_{ij}^k
$$

**约束条件 (Subject to):**

1.  **容量约束 (Capacity Constraints):**
    对于任意一条边，流经该边的所有商品的总流量不能超过该边的容量。

$$
\sum_{k \in K} x_{ij}^k \le u_{ij} \quad \forall (i, j) \in E
$$

2.  **流量守恒约束 (Flow Conservation Constraints):**
    对于每一种商品和每一个节点，净流量必须等于该节点的供给/需求。

$$
\sum_{i: (i, j) \in E} x_{ij}^k - \sum_{l: (j, l) \in E} x_{jl}^k =
\begin{cases}
-d_k & \text{if } j = s_k \\
d_k & \text{if } j = t_k \\
0 & \text{otherwise}
\end{cases}
\quad \forall j \in V, \forall k \in K
$$

- 该公式表示：对于商品 $k$ 和节点 $j$，总流入量减去总流出量，必须等于节点 $j$ 对商品 $k$ 的“产出量”。源点 $s_k$ 产出 $d_k$（净流出为 $d_k$），汇点 $t_k$ 消耗 $d_k$（净流入为 $d_k$），中间节点不产出也不消耗（流入等于流出）。

3.  **非负约束 (Non-negativity Constraints):**
    流量不能为负。
    
$$
x_{ij}^k \ge 0 \quad \forall (i, j) \in E, \forall k \in K
$$


---

**注:**

*   如果这是一个 **可行性问题**，则没有目标函数，只需找到满足所有约束条件的 $x_{ij}^k$ 即可。
*   如果要求流量为整数（例如，运输的货物不能分割），则 $x_{ij}^k$ 必须为整数变量。这将问题从一个（可在多项式时间内求解的）线性规划问题转变为一个（NP-hard的）**整数规划 (Integer Programming, IP)** 问题。


## 实现思路

主要分为两部分：

1. 通过最短路打分+筛边来进行原始问题可行域的缩域
2. 应用 PDHG 来求最优解

### coding env

包管理器使用 uv 或者 miniconda

- Python 3.11 ，用与之兼容的 PyTorch（最近稳定版 2.x）；
- CUDA 选 PyTorch 官方支持的 12.6 （`nvcc --version` 命令可以查看版本）；
- 其他科学库用与之兼容的最新稳定版本（NumPy、SciPy 等）。

### FlowShrink
> 在这里完善内容

### PDHG
> 在这里完善内容


## 性能测试

性能测试主要包括：
1. 缩域后 PDHG 迭代轮次
2. 整体求解时间/加速比

> 后续进行内容补充


## Real-world 数据与收敛判别

本项目已加入 TNTP SiouxFalls 数据集转换脚本，用于构造 real-world MCNF test case。转换后的数据保持原始 OD demand 单位，默认使用相对残差作为 PDHG 收敛判别，避免不同数据尺度下绝对残差不可比的问题。

### 绝对残差与相对残差

PDHG 迭代中的约束算子记为

$$
K(x, X) = A x - S(X)
$$

其中 $x$ 是按边和商品展开的流量变量，$X$ 是每个商品的实际配送量，$A$ 是 node-arc incidence operator，$S(\cdot)$ 将商品配送量映射为节点-商品守恒项。

**绝对残差**直接使用未归一化的 primal/dual violation：

$$
r_p^{abs} = \|A x - S(X)\|_2
$$

$$
r_d^{abs} =
\sqrt{
\left\|\frac{x^{t+1}-x^t}{\tau} + A^\top (Y^{t+1}-Y^t)\right\|_2^2
+
\left\|\frac{X^{t+1}-X^t}{\tau} - S^\top (Y^{t+1}-Y^t)\right\|_2^2
}
$$

绝对残差的数学意义是原始可行性和对偶一阶最优性条件的实际违反量。它适合同一数据生成机制、同一 demand 尺度下的横向比较。但如果一个 case 的单商品需求为 $1\sim10$，另一个 case 的 OD demand 为几百到几千，同一个绝对阈值会代表完全不同的数值精度要求。

**相对残差**对残差按问题自身尺度归一化：

$$
r_p^{rel}
=
\frac{\|A x - S(X)\|_2}
{\max(1, \|A x\|_2, \|S(X)\|_2, \|S(d)\|_2)}
$$

$$
r_d^{rel}
=
\frac{\|r_d\|_2}
{\max(1, \|x/\tau\|_2, \|K^\top (Y^{t+1}-Y^t)\|_2, \|p\|_2)}
$$

这里 $d$ 是 OD demand 向量，$S(d)$ 表示把完整需求放入节点-商品守恒右端项后的尺度；$p$ 是流量变量对应的线性边成本向量。代码实现中，dual residual 的 primal block 包含流量变量和配送量变量，即 $x$ 可理解为 $[x, X]$，而 $p$ 按商品数扩展到所有流量变量。

命令行提供两种收敛判别：

```bash
python PDHG/main.py --data data/siouxfalls_mcnf.npz --rel-res
python PDHG/main.py --data data/siouxfalls_mcnf.npz --abs-res
```

默认使用 `--rel-res`。对于 real-world 数据，推荐保留原始 OD demand，并用相对残差报告收敛；`--abs-res` 主要用于复现实验或与早期合成图结果对照。

### TNTP SiouxFalls 转换关系

转换脚本位于 `scripts/convert_siouxfalls.py`，默认读取 `../TNTP/SiouxFalls`，输出 `data/siouxfalls_mcnf.npz`：

```bash
python scripts/convert_siouxfalls.py
```

当前 SiouxFalls 转换结果为：

- 节点数：`N = 24`
- 有向边数：`M = 76`
- commodity 数：`K = 528`
- 总 OD demand：`360600.0`

字段对应关系如下：

| TNTP / CSV 字段 | 计算数据字段 | 用途 |
| --- | --- | --- |
| `init_node` | `edge_src` | 有向边起点，节点编号从 TNTP 的 1-based 转为 0-based |
| `term_node` | `edge_dst` | 有向边终点，节点编号从 TNTP 的 1-based 转为 0-based |
| `free_flow_time` | `edge_cost`, `adjacency[u, v]` | 默认线性边成本；同时作为 warm start 最短路图权重 |
| `length` | 可选 `edge_cost` | 通过 `--cost-field length` 可改用长度作为边成本 |
| `capacity` | `edge_capacity` | 当前 MCNF 模型中的共享硬容量上界 |
| `O` | `commodity_src` | OD 起点，1-based 转 0-based |
| `D` | `commodity_dst` | OD 终点，1-based 转 0-based |
| `Ton` | `commodity_demand` | commodity demand，默认不缩放 |

转换后同时保存两类图表示：

- `adjacency`：$N \times N$ 带权邻接矩阵。该矩阵用于 warm start 中的最短路/拥塞感知路径生成。
- `edge_src / edge_dst` 与可选的 `A_inc`：定义 PDHG 迭代使用的 node-arc incidence operator。实际计算中不显式乘 dense `A_inc`，而是通过边起终点索引完成 `A_matvec` 和 `AT_matvec`。

需要注意的是，SiouxFalls 原始 TNTP 数据来自 traffic assignment 场景，`capacity` 通常作为 BPR 拥堵函数参数。本项目转换后求解的是线性边成本、共享硬容量和二次未配送惩罚组成的 MCNF 问题，因此 objective 不应直接与 TNTP 文献中的交通分配 objective 对比。

### TNTP Anaheim 转换关系

转换脚本位于 `scripts/convert_anaheim.py`，默认读取 `../TNTP/Anaheim`，输出 `data/anaheim_mcnf.npz`：

```bash
python scripts/convert_anaheim.py
```

当前 Anaheim 转换结果为：

- 节点数：`N = 416`
- 有向边数：`M = 914`
- commodity 数：`K = 1406`
- 总 OD demand：`104694.4`

字段对应关系如下：

| TNTP 字段 | 计算数据字段 | 用途 |
| --- | --- | --- |
| `init_node` | `edge_src` | 有向边起点，节点编号从 TNTP 的 1-based 转为 0-based |
| `term_node` | `edge_dst` | 有向边终点，节点编号从 TNTP 的 1-based 转为 0-based |
| `free_flow_time` | `edge_cost`, `adjacency[u, v]` | 默认线性边成本；同时作为 warm start 最短路图权重 |
| `length` | 可选 `edge_cost` | 通过 `--cost-field length` 可改用长度作为边成本 |
| `capacity` | `edge_capacity` | 当前 MCNF 模型中的共享硬容量上界 |
| `b` | `edge_b` | 保留原始 BPR 参数，不直接进入当前线性 MCNF objective |
| `power` | `edge_power` | 保留原始 BPR 参数，不直接进入当前线性 MCNF objective |
| `speed` | `edge_speed` | 保留原始速度字段 |
| `toll` | `edge_toll` | 保留原始收费字段 |
| `link_type` | `edge_link_type` | 保留原始 link type |
| `Origin` | `commodity_src` | OD 起点，1-based 转 0-based |
| trip table 中的目的节点 | `commodity_dst` | OD 终点，1-based 转 0-based |
| trip table 中的 OD flow | `commodity_demand` | commodity demand，默认不缩放 |

Anaheim 没有 SiouxFalls 使用的 `CSV-data/*_od.csv`，因此脚本直接解析标准 TNTP `Anaheim_trips.tntp`。原始网络的 `<FIRST THRU NODE>` 为 `39`，该信息保存在 `metadata_json` 中；当前 MCNF schema 不额外添加“zone 不能作为中转点”的约束。

### TNTP Chicago-Sketch 转换关系

转换脚本位于 `scripts/convert_chicago_sketch.py`，默认读取 `../TNTP/Chicago-Sketch`，输出 `data/chicago_sketch_mcnf.npz`：

```bash
python scripts/convert_chicago_sketch.py
```

当前 Chicago-Sketch 转换结果为：

- 节点数：`N = 933`
- 有向边数：`M = 2950`
- commodity 数：`K = 93135`
- 非自环总 OD demand：`1137493.44`
- 原始 trip table 声明总 OD flow：`1260907.4400005303`
- 跳过的 self demand：`123414.0`

字段对应关系如下：

| TNTP 字段 | 计算数据字段 | 用途 |
| --- | --- | --- |
| `init_node` | `edge_src` | 有向边起点，节点编号从 TNTP 的 1-based 转为 0-based |
| `term_node` | `edge_dst` | 有向边终点，节点编号从 TNTP 的 1-based 转为 0-based |
| `free_flow_time`, `length`, `toll` | `edge_cost`, `adjacency[u, v]` | 默认线性边成本为 generalized cost：`free_flow_time + 0.04 * length + 0.02 * toll` |
| `length` | 可选 `edge_cost` | 通过 `--cost-field length` 可改用长度作为边成本 |
| `capacity` | `edge_capacity` | 当前 MCNF 模型中的共享硬容量上界 |
| `free_flow_time` | `edge_free_flow_time` | 保留原始 free-flow time；该数据集中有 774 条边为 0 |
| `b` | `edge_b` | 保留原始 BPR 参数，不直接进入当前线性 MCNF objective |
| `power` | `edge_power` | 保留原始 BPR 参数，不直接进入当前线性 MCNF objective |
| `speed` | `edge_speed` | 保留原始速度字段 |
| `toll` | `edge_toll` | 保留原始收费字段 |
| `link_type` | `edge_link_type` | 保留原始 link type |
| `Origin` | `commodity_src` | OD 起点，1-based 转 0-based |
| trip table 中的目的节点 | `commodity_dst` | OD 终点，1-based 转 0-based |
| trip table 中的 OD flow | `commodity_demand` | commodity demand，默认不缩放；`src == dst` 的 self demand 不生成 commodity |

Chicago-Sketch 的 README 给出 generalized cost weights：`toll_factor = 0.02 minutes/cent`，`distance_factor = 0.04 minutes/mile`。由于该网络包含 `free_flow_time = 0` 的 centroid connector，默认用 generalized cost 作为 `edge_cost`，避免 `adjacency` 中的 0 同时表示“无边”和“零成本边”。脚本会用包含 self demand 的解析总和校验 `<TOTAL OD FLOW>`，但只把非自环正需求写入 MCNF commodity。

### 本次工作的经验

1. 真实数据的难度不只由图规模决定。SiouxFalls 只有 24 个节点和 76 条边，但完整 OD 产生 528 个 commodity，变量规模为 $76 \times 528$，且 demand 数值远大于合成数据。

2. 为了让 real-world case 站得住脚，应优先保留原始 demand，并使用尺度无关的相对残差；通过 `demand_scale` 改小 demand 虽然能加速收敛，但实际改变了问题实例。

3. warm start 使用的邻接矩阵和 PDHG 使用的关联矩阵应显式区分。邻接矩阵负责最短路生成，关联矩阵或边起终点索引负责守恒约束计算；转换脚本必须保证两者的边权、边顺序和节点编号一致。

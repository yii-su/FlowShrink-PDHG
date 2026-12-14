# 基础 TEN：GÉANT 18 小时因子实验计划

## 实验边界与规模

本计划沿用 [Abilene 六小时因子实验](基础TEN-6小时Abilene-因子实验计划.md) 的 13+2 场景，按 [时变数据集构造方法](../时变数据集的选择与问题构造方法.md) 将 72 个真实 OD 矩阵合成一个 TEN 问题。GÉANT 的采样间隔是 15 分钟，故 72 个释放槽覆盖 18 小时，用于在相同槽数下检验相对 Abilene 更大的真实需求实例。跨数据集比较同时报告 \(N,M,K,Q,H,\Delta\)，不能将时间或迭代差归因于单一规模因素。

| 默认实例属性 | 取值 |
|---|---|
| 源数据 | SNDlib GÉANT，`time_varying_data/geant/` 下的 `sndlib-geant.txt` 和 `directed-geant-uhlig-15min-over-4months-ALL-native` |
| 默认连续窗口 | 首个矩阵 `20050504-1530`，末个矩阵 `20050505-0915`；观测区间右端为 09:30（按文件时间戳） |
| 拓扑与需求 | 22 个节点、36 条物理链路、72 条有向弧；454 个活跃 OD、31,168 个正需求批次 |
| 数据尺度 | 每槽 900 秒，MBITPERSEC 乘 900 得 Mbit；默认窗口 \(d_{\rm ref}=6914.51415\) Mbit，总需求约 \(2.94129\times10^9\) Mbit |
| 合成运输时间 | 链路球面距离的 nearest-rank \(Q_{0.9}=2655.672347\) km，\(v_0=1327.836174\) km/槽；1、2、4、5 槽弧分别有 64、4、2、2 条 |

本地 `20050504-1500` 和 `20050504-1515` 的需求段为空，默认从后续首个完整窗口开始。按固定间隔逐槽取文件；缺失、文件无有效正需求或解析失败时另选连续窗口，不填造整槽。各矩阵只将非对角正需求生成批次，未列出的 OD 不生成批次。归一化用窗口内全部正批次的 Mbit 中位数 \(d_{\rm ref}\)，每个场景共用该值。拓扑文件的预安装容量为零，模块字段仅描述可安装容量；本实验用真实 OD 和真实拓扑，容量、成本演化及运输时间均按实验规则合成。

每条物理链路在计算 \(Q_{0.9}\) 时计一次。距离模式取 \(\tau_e=\max(1,\lfloor\ell_e/v_0+0.5\rfloor)\)，正反向弧共用 \(\tau_e\)。长度尺度用于形成多槽在途耦合；既不是实测传播时间，也不能跨拓扑作速度比较。无等待弧，一次过弧占用 \([t,t+\tau_e)\) 的所有容量槽。对 \(T_k\) 取按整数弧时延加权的 OD 最短运输时间，\(L_{\rm tight}=\max(1,\lceil Q_{0.75}(T_k)\rceil)\)，\(L_{\rm base}=\max_k T_k\)，\(L_{\rm wide}=L_{\rm base}+2\)。批次在 \(r=0,\ldots,71\) 释放，截止时间 \(D_q=r+L\)，状态终点 \(H=71+L\)。

| 服务窗口 | \(L\)（槽／分钟） | \(H\)（槽／分钟） | 时间上不可交付批次 | 对应需求占比 |
|---|---:|---:|---:|---:|
| tight | 4／60 | 75／1,125 | 4,417 | 12.32% |
| base | 7／105 | 78／1,170 | 0 | 0% |
| wide | 9／135 | 80／1,200 | 0 | 0% |

这些统计由输入构造得到。正式扩展时可用 `--start` 追加不重叠的 `20050506-0000` 和 `20050508-0000` 两个完整窗口，分别重复整张矩阵；跨窗口汇总按窗口分组。

## 容量、成本与 deadline

- 先按整数运输时间求每个活跃 OD 的最短路径；时延并列时按有向弧索引序列确定唯一参考路径。将所有批次的归一化需求沿参考路径装载，每次过弧从出发到到达前逐槽累加。对每条弧的正负载取 0.75 分位数 \(b_e\)，无正负载弧用其余弧的 \(b_e\) 中位数填补，取基准容量 \(c_e^0=b_e/\rho,\ \rho=0.8\)。
- 参考负载在 \(L_{\rm base}\) 下用全部批次校准一次。紧、宽对照复用这一容量向量及静态成本；只调整 deadline 和相应的时域。紧窗口中时间上不可交付的批次保留在目标函数和总需求分母中。基础窗口保证至少一条时间可行路径，容量约束仍可能限制交付。
- 弧基准成本 \(p_e^0=\ell_e/\operatorname{median}(\ell)\)，用于计算弧出发时刻的运输代价。另按 \(p_e^0\) 计算 OD 的最小静态路径成本 \(\bar p_k\)，设置未交付平方项 \(w_q(d_q-X_q)^2\) 的权重 \(w_q=10\bar p_k/d_q\)。该成本最短路仅用于惩罚定标；容量定标使用前述时延最短路。
- 时变成本、容量均从各自基准值开始。每条弧在每个后续槽以概率 \(\pi\) 更新为对应基准值乘 \(1+\alpha z\)，\(z\sim U[-1,1]\)，否则沿用上一槽。成本和容量分别用 seed 和 seed + 1,000,003；同一 seed 内共享随机门和幅度抽样。记录实际变化次数及其占 \(M(H-1)\) 的比例。这里的“静态”仅指链路成本和容量，需求仍随时间变化。

## 因子矩阵

主矩阵 13 个场景固定 \(L=L_{\rm base}\)。紧、宽窗口是两个独立敏感性对照。每个场景使用 seed 1、2、3，共 45 个 NPZ；三个静态场景的数组不随 seed 变化，保留对应文件以便同一批运行和配对，统计时不作独立观测。每个 seed 下成本、容量的四个组合与相应的联合场景一一对应。

| 场景文件前缀 | 成本 \(\pi_p\) | 成本 \(\alpha_p\) | 容量 \(\pi_c\) | 容量 \(\alpha_c\) | \(L\) |
|---|---:|---:|---:|---:|---:|---|
| static | 0 | 0 | 0 | 0 | base |
| cost_p0.1_a0.1 | 0.1 | 0.1 | 0 | 0 | base |
| cost_p0.1_a0.3 | 0.1 | 0.3 | 0 | 0 | base |
| cost_p0.5_a0.1 | 0.5 | 0.1 | 0 | 0 | base |
| cost_p0.5_a0.3 | 0.5 | 0.3 | 0 | 0 | base |
| capacity_p0.1_a0.1 | 0 | 0 | 0.1 | 0.1 | base |
| capacity_p0.1_a0.3 | 0 | 0 | 0.1 | 0.3 | base |
| capacity_p0.5_a0.1 | 0 | 0 | 0.5 | 0.1 | base |
| capacity_p0.5_a0.3 | 0 | 0 | 0.5 | 0.3 | base |
| joint_p0.1_a0.1 | 0.1 | 0.1 | 0.1 | 0.1 | base |
| joint_p0.1_a0.3 | 0.1 | 0.3 | 0.1 | 0.3 | base |
| joint_p0.5_a0.1 | 0.5 | 0.1 | 0.5 | 0.1 | base |
| joint_p0.5_a0.3 | 0.5 | 0.3 | 0.5 | 0.3 | base |
| deadline_tight | 0 | 0 | 0 | 0 | tight |
| deadline_wide | 0 | 0 | 0 | 0 | wide |

分析以相同窗口和 seed 配对。成本组与静态组对比时固定容量，容量组与静态组对比时固定成本；联合场景可用同一 \((\pi,\alpha)\) 下的 \(Y_{\rm joint}-Y_{\rm cost}-Y_{\rm cap}+Y_{\rm static}\) 描述交付率、未交付量或利用率的联合效应。成本系数在场景间会变，因此目标值主要用于同一实例的求解器比较。deadline 结果单列，先报告仅由运输时间决定的不可交付量，再与实际未交付量并列。

## 求解与记录

| 比较目的 | 配对项 | 证据 |
|---|---|---|
| 核对同一 TEN 问题的求解质量 | MOSEK CPU 参考解与冷启动 PDHG、热启动 PDHG、MPAX | 每个实例各方法的状态、目标值、约束误差和相对目标差 |
| 量化热启动收益 | 同一 NPZ 的 PDHG 冷启动和拥塞感知热启动 | 迭代数、求解时间、端到端时间及热启动开销 |
| 区分时变与 deadline 的效果 | 上述单因素、联合及静态 deadline 对照 | 交付率、未交付需求、弧槽利用率和跳变次数 |

快检每个场景、每个 seed 各运行一轮。PDHG 使用 FP64 与默认编译设置，热启动用 10 轮拥塞感知路由。MPAX 启用 JIT、关闭自身 warm start。三种快检共用混合容差（EPS_ABS=1e-2、EPS_REL=1e-7），要求原始和对偶的无穷范数残差及原对偶目标差同时达标。MOSEK 在 CPU 上运行。按同一 NPZ 重算流守恒、容量超限、交付恒等式及边界误差，保留各自停止状态和残差。MOSEK 返回最优且通过参考解可行性检查时，报告 \(\lvert f-f_{\rm ref}\rvert/\max(1,\lvert f_{\rm ref}\rvert)\)。超时、内存不足或未收敛单独计数，缺参考值的行留空。

每行以窗口、场景、seed、求解器标识，记录计算设备、迭代数、目标值、上述约束误差、求解时间、端到端时间和峰值内存。端到端时间包含构模、编译及热启动等实际开销。需求满足率用 \(\sum_q X_q/\sum_q d_q\)，总未交付量用 \(\sum_q(d_q-X_q)\)，用 \(d_{\rm ref}\) 换算为 Mbit。容量利用率按弧槽占用量除以该槽容量，汇总 P50、P90、P99 和最大值。利用率与部分约束指标需用解向量按 formulation 重算；现有 CLI 日志只输出部分指标。正式汇总按 seed 配对，列中给出每个 seed 或中位数及范围。快检结果只用于确认运行条件。

## 实例生成与运行命令

在仓库根目录运行。NPZ 记录源拓扑与 72 个矩阵路径、单位与尺度、批次索引、容量参考窗口、运输时间分布、因子、seed、实际跳变数及 deadline 不可交付需求量。所有方法读取同一路径。

```bash
out=experiments/geant_18h/instances/20050504-1530
python TV-PDHG/sndlib_problem.py --dataset geant --start 20050504-1530 \
  --all-factors --seed 1 --seed 2 --seed 3 --output-dir "$out"

problem="$out/joint_p0.5_a0.3-distance-seed=1.npz"
conda run --no-capture-output -n pdpd python -u TV-PDHG/mosek_main.py \
  --problem "$problem" --solver mosek --device cpu --verbose
conda run --no-capture-output -n pdpd python -u TV-PDHG/cold_start_main.py \
  --problem "$problem" --device cuda:0 --verbose
conda run --no-capture-output -n pdpd python -u TV-PDHG/rapdhg_warm_start_tv.py \
  --problem "$problem" --device cuda:0 --verbose
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n mpax_env python -u TV-MPAX/main.py \
  --problem "$problem" --device gpu --eps-abs 1e-2 --eps-rel 1e-7 --verbose
```

在默认窗口先跑 `static` 和 `joint_p0.5_a0.3` 的 seed 1，核对参考目标、误差及内存。按当前求解器对弧出发变量的索引规则，基础窗口约有 1,515 万个出发变量，建议串行记录构模峰值，再运行全因子。日志放在 `experiments/geant_18h/distance/logs/20050504-1530/`，文件名按场景、seed、方法编号，记录每轮命令和退出状态。后备窗口待默认窗口的比较跑通后追加。

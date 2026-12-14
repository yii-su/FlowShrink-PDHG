# 基础 TEN：Abilene 六小时因子实验计划

## 实验边界与问题规模

- 数据：SNDlib Abilene 连续 6 小时，72 个 5 分钟 OD 矩阵；默认起点 `20040301-0000`，起点可通过 `--start` 指定，必须存在完整连续窗口。OD 矩阵提供真实时变需求，链路成本和容量按 protocol 合成。
- 释放槽：\(r=0,\ldots,71\)。状态时域随服务窗口扩展为 \(H=71+L\)，容量数组为 \(M\times H\)，deadline 为 \(D_q=r_q+L\)。所有末端批次保留完整服务时间。
- 流量字段单位为 Mbit/s，先乘 300 秒转换为每槽 Mbit，再用 72 槽全部正需求的中位数 \(d_{\rm ref}\) 归一化。容量按同一 \(d_{\rm ref}\) 尺度归一化。
- 距离方案按物理无向链路端点球面距离估计值的 90 分位数校准：Abilene 有 15 条物理链路，nearest-rank \(Q_{0.9}=1570.97\) km，故使用 `--travel-time-mode distance --distance-km-per-slot 785.49`（\(v_0=Q_{0.9}/2\)）。弧时延为 \(\tau_e=\max\{1,\lfloor \ell_e/v_0+0.5\rfloor\}\)，正反向弧相同。默认六小时窗口中，30 条有向弧的 1、2、3 槽数量分别为 24、4、2。该尺度是依 Abilene 端点球面距离分布确定的合成相对值，用于体现不同弧运输槽数及在途流量跨连续容量槽的耦合，不是真实运输时间或物理速度；不同实例重新按各自的 \(Q_{0.9}\) 校准，参数值之间不可作为速度比较。若按真实光纤传播时延并映射到当前 5 分钟槽，所有弧都会因最小 1 槽规则退化为 1 槽，无法达到本设计目的。主矩阵共享该尺度。弧基准代价仍为球面距离除以全网距离中位数；`hop` 可用于每弧 1 槽的对照。
- 令 \(T_k=\min_{P:s_k\to d_k}\sum_{e\in P}\tau_e\)，只对六小时内出现正需求的 OD 商品计算；这里的最短路按整数弧运输时间加权，不按 hop 数计算。紧、基础/正常、宽服务窗口分别为 \(L_{\rm tight}=\max\{1,\lceil Q_{0.75}(T_k)\rceil\}\)、\(L_{\rm base}=\max_k T_k\)、\(L_{\rm wide}=L_{\rm base}+2\)，Abilene 当前得到 4、6、8 槽。默认六小时窗口的 tight 设置使 9,490 个批次中 2,146 个的最短路时延超过 deadline；base 与 wide 下均无此类时间不可行批次。基础窗口保证每个纳入的需求 OD 存在时间可行最短路，不保证容量可行；紧窗口允许部分较长时延 OD 因 deadline 不可服务；宽窗口比基础窗口多 2 槽，为较慢替代路径留出余量。无等待弧时，路径运输时间为沿途各弧 \(\tau_e\) 之和。problem metadata 保存三档窗口、最终时域以及所选窗口下不可行批次数和需求量；紧窗口的不可行比例会受整数时延和分位数并列影响，不一定恰为 25%。
- 未交付权重为 \(w_q=\lambda\bar p_k/d_q\)，默认 \(\lambda=10\)，其中 \(\bar p_k\) 是静态基准成本下商品最短路代价。保留 `--lambda-weight` 用于后续敏感性研究。

## 因子矩阵

主矩阵采用 13 个核心场景，一次只改变成本或容量时序，再加入少量联合场景。所有场景共享 OD 窗口、运输时间、服务窗口 \(L_{\rm base}\)、\(\rho=0.8\)、\(\lambda=10\) 与随机种子。成本和容量使用独立随机流；相同 seed 下各场景复用相同的变化门和幅度抽样，实现配对比较。

| 场景 | 成本变化概率 \(\pi_p\) | 成本幅度 \(\alpha_p\) | 容量变化概率 \(\pi_c\) | 容量幅度 \(\alpha_c\) |
|---|---:|---:|---:|---:|
| Static-Ref | 0 | 0 | 0 | 0 |
| Cost-P10-A10 | 0.1 | 0.1 | 0 | 0 |
| Cost-P10-A30 | 0.1 | 0.3 | 0 | 0 |
| Cost-P50-A10 | 0.5 | 0.1 | 0 | 0 |
| Cost-P50-A30 | 0.5 | 0.3 | 0 | 0 |
| Cap-P10-A10 | 0 | 0 | 0.1 | 0.1 |
| Cap-P10-A30 | 0 | 0 | 0.1 | 0.3 |
| Cap-P50-A10 | 0 | 0 | 0.5 | 0.1 |
| Cap-P50-A30 | 0 | 0 | 0.5 | 0.3 |
| Joint-P10-A10 | 0.1 | 0.1 | 0.1 | 0.1 |
| Joint-P10-A30 | 0.1 | 0.3 | 0.1 | 0.3 |
| Joint-P50-A10 | 0.5 | 0.1 | 0.5 | 0.1 |
| Joint-P50-A30 | 0.5 | 0.3 | 0.5 | 0.3 |

服务窗口敏感性另加两项：`deadline_tight`、`deadline_wide`，保持静态成本/容量和其余参数不变。它们不并入主因子交互矩阵，避免把由可行路径集合变化造成的影响误归因于时变因素。容量基准负载率 \(\rho=0.8\) 先固定；若需要研究负载难度，再将其作为单独因子（建议 0.7、0.8、0.9），不要与主矩阵混跑。

每个场景在多个可用的连续六小时窗口上重复。开发/复现阶段保留 `--seed` 输入，正式报告时预注册 3 个 seed（1–3）；不要把随机种子当作因子解释。保存参数值与实际发生的跳变次数，72 槽有限长度下经验概率会偏离设定概率。

## 输出与对比

- 每个 `.npz` problem 记录源矩阵路径、单位换算/归一化尺度、窗口起点、因子 cell、seed、\(L,H,\rho,\lambda\)、成本/容量实际变化次数及 deadline 不可行需求。
- 结果至少报告：MOSEK objective、PDHG objective、两者相对目标差、PDHG 迭代数/残差/收敛状态、求解器时间和端到端时间、需求满足率、总 unmet demand、容量利用率分位数及最大值。
- 同一场景和 seed 的四个求解器读取同一个 problem 文件，保证目标函数、时变成本、容量、批次索引完全相同。

## 可复用命令

从仓库根目录运行。以下命令共用已生成的 `Joint-P50-A30`、seed 1 的 distance NPZ。

```bash
problem=experiments/abilene_6h_distance785/instances/20040301-0000/joint_p0.5_a0.3-distance785-seed=1.npz
conda run --no-capture-output -n pdpd python -u TV-PDHG/mosek_main.py \
  --problem "$problem" --solver mosek --device cpu --verbose
conda run --no-capture-output -n pdpd python -u TV-PDHG/cold_start_main.py \
  --problem "$problem" --device cuda:0 --verbose
conda run --no-capture-output -n pdpd python -u TV-PDHG/rapdhg_warm_start_tv.py \
  --problem "$problem" --device cuda:0 --verbose
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n mpax_env python -u TV-MPAX/main.py \
  --problem "$problem" --device gpu --eps-abs 1e-2 --eps-rel 1e-7 --verbose
```

## PDHG冷热启动与MOSEK参考解的fastcheck实验运行方法

在scripts目录下创建运行脚本，满足如下要求：
- 脚本名称：
    - run_abilene_6h_pdhg_cold_start_fastcheck.sh
    - run_abilene_6h_pdhg_warm_start_fastcheck.sh
    - run_abilene_6h_mosek.sh
- 运行设备：指定cuda:0运行PDHG，CPU运行mosek。沙箱中需要提权运行，否则GPU不可见
- 运行conda环境：pdpd
- 13+2个场景组合
- mosek参考解，PDHG冷启动、热启动各运行1轮
- 随机种子seed选择3个：{1,2,3}
- PDHG 冷、热启动与 MPAX 共用 `--eps-abs 1e-2 --eps-rel 1e-7`，要求原始和对偶的无穷范数残差及原对偶目标差同时达标。三种快检脚本均可用 `EPS_ABS`、`EPS_REL` 覆盖容差。
- distance785 日志存放到 `experiments/abilene_6h/distance785/`，可用 `OUT_DIR` 指定日志目录。开启 `--verbose` 收集并展示求解进度。文件命名方式：场景-种子-求解器-fastcheck.txt。MOSEK 参考解的文件名省略 fastcheck
    - 例：Cost-P10-A10-seed=2-pdhg_cold_start-fastcheck.txt
    - Static-Ref-seed=3-pdhg_warm_start-fastcheck.txt
    - Cap-P50-A30-seed=1-mosek.txt
- 实验log文件在一轮运行前后加入明显的delimiter，写明本轮运行的参数设置

## MPAX求解器fastcheck实验运行方法

在scripts目录下创建MPAX求解器快速验证脚本，满足如下要求：
- 脚本名称：run_abilene_6h_mpax_fastcheck.sh
- 运行设备：cuda:0，沙箱中需要提权运行，否则GPU不可见
- 运行conda环境：mpax_env
- 13+2个场景组合只运行1轮
- 随机种子seed选择3个：{1,2,3}
- MPAX 启用 JIT，关闭自身的 warm start，沿用与 PDHG 相同的混合容差。
- distance785 日志存放到 `experiments/abilene_6h/distance785/`，可用 `OUT_DIR` 指定日志目录。开启 `--verbose`，在终端显示迭代进度并同步写入日志。文件命名方式：场景-种子-求解器-fastcheck.txt
    - 例：Static-Ref-seed=3-mpax-fastcheck.txt
- 实验log文件在一轮运行前后加入明显的delimiter，写明本轮运行的参数设置

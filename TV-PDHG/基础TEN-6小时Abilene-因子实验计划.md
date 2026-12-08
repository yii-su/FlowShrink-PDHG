# 基础 TEN：Abilene 六小时因子实验计划

## 实验边界与问题规模

- 数据：SNDlib Abilene 连续 6 小时，72 个 5 分钟 OD 矩阵；默认起点 `20040301-0000`，起点可通过 `--start` 指定，必须存在完整连续窗口。OD 矩阵提供真实时变需求，链路成本和容量按 protocol 合成。
- 释放槽：\(r=0,\ldots,71\)。状态时域随服务窗口扩展为 \(H=71+L\)，容量数组为 \(M\times H\)，deadline 为 \(D_q=r_q+L\)。所有末端批次保留完整服务时间。
- 流量字段单位为 Mbit/s，先乘 300 秒转换为每槽 Mbit，再用 72 槽全部正需求的中位数 \(d_{\rm ref}\) 归一化。容量按同一 \(d_{\rm ref}\) 尺度归一化。
- 基础弧运输时间取 1 槽。Abilene 的经纬坐标用于构造弧基准代价：球面距离除以全网距离中位数。若以后启用距离运输时间，必须显式输入 `distance-km-per-slot`，不能从窗口长度反推。
- \(L\) 由拓扑/需求的时间可行性设施选择：对六小时内出现的 OD 计算最短运输时间。基础窗口 \(L_{\rm base}\) 取这些最短时间的最大值，保证所有拓扑可达 OD 有时间可行路径；紧窗口取 75 分位数向上取整，宽窗口为 \(L_{\rm base}+2\)。problem metadata 保存三个窗口、不可行批次量和最终时域。因无等待弧，最短路按弧运输时间连续相加。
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

每个场景在多个可用的连续六小时窗口上重复。开发/复现阶段保留 `--seed` 输入，计划正式报告时可预注册 5 个 seed（1–5）；不要把随机种子当作因子解释。保存参数值与实际发生的跳变次数，72 槽有限长度下经验概率会偏离设定概率。

## 输出与对比

- 每个 `.npz` problem 记录源矩阵路径、单位换算/归一化尺度、窗口起点、因子 cell、seed、\(L,H,\rho,\lambda\)、成本/容量实际变化次数及 deadline 不可行需求。
- 结果至少报告：MOSEK objective、PDHG objective、两者相对目标差、PDHG 迭代数/残差/收敛状态、求解器时间和端到端时间、需求满足率、总 unmet demand、容量利用率分位数及最大值。
- 同一 problem 文件必须由 MOSEK 和 PDHG 读取，保证目标函数、时变成本、容量、批次索引完全相同。

## 可复用命令

```bash
python TV-PDHG/abilene_problem.py --list-factors
python TV-PDHG/abilene_problem.py --start 20040301-0000 --factor joint_p0.5_a0.3 --seed 1 --output instances/abilene_6h_joint_s1.npz
python TV-PDHG/mosek_main.py --problem instances/abilene_6h_joint_s1.npz --solver both --device cpu
python TV-PDHG/rapdhg_cold_start_tv.py --problem instances/abilene_6h_joint_s1.npz --device cuda:0 --verbose
```

## 实验运行方法

在scripts目录下创建运行脚本，满足如下要求：
- 运行设备：指定cuda:0运行PDHG，CPU运行mosek。
- 运行conda环境：pdpd
- 13+2个场景组合
- mosek参考解运行1轮
- PDHG解运行1轮warm-up（不记录数据）+10轮measured（记录数据）
- 随机种子seed选择3个：{1,2,3}
- 其余参数采用默认值
- 原始实验运行输出log存放到experiments/abilene_6h下。文件命名方式：场景-种子-求解器.txt
    - 例：Cost-P10-A10-seed=2-pdhg_cold_start.txt；Cap-P50-A30-seed=1-mosek.txt
    - 记录完整，后续计划实现pdhg_warm_start求解器，但本次实验暂不涉及

## MPAX求解器快速验证实验运行方法

在scripts目录下创建MPAX求解器快速验证脚本，满足如下要求：
- 脚本名称：run_abilene_6h_mpax_fastcheck.sh
- 运行设备：cuda:0，沙箱中需要提权运行，否则GPU不可见
- 运行conda环境：mpax_env
- 13+2个场景组合只运行1轮
- 随机种子seed选择3个：{1,2,3}
- 开启MPAX的jit功能，以获得最佳性能；MPAX求解器的收敛判断条件为：绝对残差满足要求 or 相对残差满足要求。此处设置绝对残差tol=1e-2，相对残差tol=1e-4。在较大的实例中，往往相对残差先达标判断收敛，如果把相对残差tol设置得很小，追求绝对残差达标，可能导致残差反复震荡，MPAX无法在预期时间内（通常120s）收敛。其他参数采用默认值
- 原始实验运行输出log存放到experiments/abilene_6h下。文件命名方式：场景-种子-求解器-fastcheck.txt
    - 例：Static-Ref-seed=3-mpax-fastcheck.txt
    - 输出说明本轮运行的参数信息
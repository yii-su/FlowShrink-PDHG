## 结论先行

建议把现有方法迁移到时间展开网络上的时空分批路由：每个商品的流量批次沿“节点—时刻”图上的行驶弧和等待弧前进；根据各时段已分配负载提高拥塞弧的代价；再用构造出的时空流初始化 PDHG 的原始变量，用到达时刻相关的最短路标签初始化节点势能。

这与现有静态方法的思路一致，但新增的研究问题应落在流量如何映射到时空弧、时间容量如何正确计数、时空对偶势能如何构造，以及初始化成本是否能被 PDHG 的迭代节省抵消。单纯把静态最短路算法搬到时间展开图上，创新性有限。

## 1. 报告文献反映出的时变研究脉络

我读取了报告第 1.3 节，重点核对了其中时间展开、模型约简、跨实例重优化相关的引用原文或出版方摘要。报告的引文大致形成三组：

| 研究方向 | 报告引用 | 原文内容与对热启动的关系 |
|---|---|---|
| 时变流建模与路由 | [23]–[28]、[6]–[8] | 研究随时间变化的容量、需求、行程时间、拥堵反馈、截止时间和中间存储。它们主要回答如何定义时变流问题及其可行路径，不等于已提出针对 PDHG 的时空原始—对偶热启动。 |
| 时间展开模型的规模控制 | [29]–[31]、[35] | 使用商品或空间聚合、按需构造时空节点、约简时间展开网络、Project-and-Lift，以及时间区间剪枝等方式控制规模。它们与“把粗模型的解迁移到细模型”较接近，是设计跨粒度初始化时必须对比的工作。 |
| 利用历史解或滚动窗口 | [36]–[39] | [36]–[37]讨论扰动问题或内点法的热启动；[39]比较 MIP 重优化中复用历史求解信息的效果；[38]把滚动时域与自适应细化结合。它们说明历史信息复用和滚动求解已有先例，但并未直接证明时空多商品流的 PDHG 初值迁移问题已解决。 |

比较接近你所问问题的几篇原论文：

- Fan 等，[25]：研究演化网络上的多商品流问题，把网络演化纳入求解，并讨论浓缩时间展开以削减冗余状态。它的重点是演化网络建模与模型规模，不是你现在这种按批次构造 PDHG 初值的机制。原文 DOI
- Ocampo-Giraldo 等，[29]：在时间展开网络上求解易腐商品运输问题，通过商品聚合和动态构造时空节点缩小模型，并构造辅助网络来获得较好的原始界。它已经覆盖了“时空建模、聚合、用辅助结构改善原始解质量”的部分思路，但摘要没有表明其工作是 PDHG 的热启动方法。原文 DOI
- Belières 等，[30]：通过约简时间展开网络上的冗余时空节点和弧，再把约简网络求解结果交给后续精确算法。这会与“粗时间展开图求解后映射到细图”形成较近的先例。原文 DOI
- Figueroa González 等，[31]：研究将基础网络上的投影解提升到时间展开网络，并关注提升后可行性及时间取整误差。若你的方法主打粗到细映射或 Project-and-Lift，需要明确和这类方法的区别。原文 DOI
- Hoch 与 Liers，[38]：把滚动时域与自适应时间细化结合，从粗时间离散的解出发，对当前解附近的区域再优化。它构成滚动窗口和粗细时间粒度路线的重要相关工作。原文 DOI
- Bolusani 等，[39]：组织重优化竞赛，比较输入变化后复用历史求解信息的效果。它支持“重优化收益受扰动大小、扰动结构和求解器状态维护方式影响”这一判断，但不是时变 MCNF 专门算法。原文 DOI

已有时变多商品流工作主要做了：时间展开及其变体、时间依赖行程和截止时间约束、动态网络与拥堵反馈、时空模型约简、滚动重优化、历史解的通用复用。根据报告引用的这些工作，尚不能说已有文献已经完成了“将批次拥塞感知路由转成时空初值，并为 PDHG 协同构造原始与对偶变量”的完整方案；但这应表述为在本次核对的引文范围内尚未见到直接对应方案，而不是对全部文献作绝对判断。

## 2. 迁移时应如何建模和构造初值

### 时空模型

把物理节点展开为 (v,t)。对每个物理边 e=(u,v)，根据出发时刻 t 和行程时间 δₑ(t)，建立从 (u,t) 到 (v,t+δₑ(t)) 的行驶弧；再用等待弧连接 (v,t) 与 (v,t+1)。

每个商品 k 的变量相应扩展为时空弧流量 xᵏ_{a,t}。流量守恒在“节点—时刻”上满足；商品从给定释放时刻出发，并在截止时间前到达允许的目的地时间层。边容量要依业务含义定义：若容量按每个离散时段计算，就约束每个时段的负载；若车辆或流量会跨多个时段占用资源，则约束应覆盖完整占用区间，不能只把流量记在出发时刻。

### 分批路由与 PDHG 初始化

1. 将每个商品的需求拆成若干批次。每一批在时间展开图上，从其释放状态路由至满足截止时间的目的状态。
2. 令当前时空弧权重包含行驶成本和拥塞惩罚，例如依据已累计的时空负载与对应容量动态提高代价；按批次累加流量。
3. 将路由结果写入 PDHG 原始变量 x⁰。若模型有显式运达量变量，也应按被分配至目的时间层的流量设置 X⁰，避免原始变量之间一开始就出现明显流量守恒偏差。
4. 将到达标签或反向时空最短路标签写入对偶变量 Y⁰_{v,t,k}。静态版本的 Y⁰_{u,k} 是节点到商品目的地的距离；时变版本必须把时间状态也纳入标签，并处理多个允许到达时间层。
5. 与当前实现一样，应把初始化和 PDHG 求解分开计时，并检查原始残差、对偶残差、容量违反及总耗时。报告中的静态方法会用拥塞感知分批路由生成 x⁰,X⁰，并用最短路距离初始化 Y⁰；时变方案应保留这一结构，但把图、负载和势能全部扩展到时空维度。

一个关键取舍是：时间展开图通常是稀疏有向无环图，适合用时空动态规划或拓扑序最短路求标签；直接沿用静态实现的全源最短路可能不必要地扩大初始化成本和显存占用。

## 3. 三条静态热启动改造方向

下表用 1–5 分做相对判断，工作量分数越高表示工作量越大；创新性是针对报告所引文献的初步定位，不是完整新颖性结论。

| 方向 | 改造思路 | 创新性 | 工作量 | 可行性 | 主要风险 |
|---|---|---:|---:|---:|---|
| A. 时间展开图上的分批拥塞感知路由 | 将静态路径生成换成时空路径生成；按时段负载更新弧权重；累计行驶弧与等待弧流量；用时空最短路标签初始化 Y⁰。 | 3/5 | 3/5 | 4/5 | 如果只是把静态算法用于 TEN，容易被视为直接移植。需要证明时空拥塞惩罚、容量语义和对偶势能设计确实改善了 PDHG 初始残差或端到端时间。 |
| B. 滚动窗口的历史初值迁移与修复 | 把上一窗口尚未执行的路径流向后平移，截去已执行部分；对需求、拓扑、容量变化做路径修复，再据新窗口需求补充分批路由，并迁移或重建对偶势能。 | 2–3/5 | 4/5 | 4/5 | 滚动时域和重优化复用已有先例。还要处理窗口边界、在途流量、拓扑变化和截止时间收紧；若直接复制旧解，可能出现严重不可行。创新点必须落在时空解的映射、修复与收益判据上。 |
| C. 粗到细时间离散的热启动与原始—对偶提升 | 先在较粗 TEN 或 CTEN 上运行分批路由/PDHG，再把时空流映射到更细的时间层；修复时间取整、守恒和容量，并把粗层势能插值或投影为细层 Y⁰。 | 4/5 | 4–5/5 | 3/5 | [30]、[31]、[38]已覆盖网络约简、Project-and-Lift 或粗到细重优化的一般思想。要避免只做“粗解插值”，应聚焦 PDHG 原始—对偶状态如何提升、可行性修复成本何时划算，以及跨粒度的端到端收益。 |

## 4. 建议避免的重复工作

- 只做时间展开建模。 TEN、CTEN、时变行程、等待弧、截止时间约束和拥堵反馈已是报告所引研究的重要内容。你的贡献要说明热启动机制如何利用这些结构。
- 只做时间展开网络约简或粗到细解映射。 [29]–[31] 和 [38]已经涉及聚合、约简、Project-and-Lift 或粗细离散重优化。若采用这条路线，应突出面向 PDHG 的原始—对偶初值构造和修复收益。
- 只做滚动优化并复用上一时刻解。 这属于常见重优化思路，[36]–[39]也覆盖了通用扰动热启动、滚动细化和重优化基准。需要展示你的流量映射规则、修复算法、适用扰动范围和端到端收益。
- 把静态分批路由简单运行在时间展开图上。 这是合理的基线，但单独作为核心创新会偏弱。至少要分析时间标签、在途流量、等待弧、跨时段容量占用如何改变初值质量。
- 只报告迭代次数下降。 时间展开图让变量规模随时域增长，初始化即使减少迭代，也可能增加更多构造开销。应报告初始化时间、PDHG 时间、总时间、残差与可行性，并和冷启动、静态方法直接扩展、历史解迁移等基线比较。

## 推荐路线

先实现 A，作为低风险的时变版本和实验基线；如果研究设置有连续到来的需求和周期性更新，再加入 B 作为在线情形。若目标是形成更清晰的算法贡献，可以重点发展 C：把粗粒度时空路由与细粒度 PDHG 初值构造结合起来，重点研究原始流和对偶势能的映射、修复成本，以及在相同解质量下的总耗时。

相对稳妥的研究问题可以表述为：如何利用静态的拥塞感知分批路由，在粗粒度时空图上构造时空流结构，并以可控开销映射成细粒度 PDHG 的原始—对偶初值，使端到端求解时间优于冷启动和直接时空分批路由？

**证据范围：**PDF 第 1.3 节及其参考文献提供了本次分析的范围；上文列出的原论文通过 DOI/出版方记录和可访问的摘要核对。关于某方法“已覆盖”或“尚未覆盖”PDHG 时空热启动的判断，是依据核对到的论文目标与方法作出的定位推断，不等同于完整系统综述或最终新颖性结论。

## 硕士论文工作计划

> **验证已有 congestion-aware history-free warm-start 能否迁移至时间展开的多商品网络流，并探索一种低成本的跨时间粒度初始化策略，验证其是否具有初步可行性和加速潜力。**

不追求在 TV-MCNF 上建立完整的新理论、不全面探索所有 CTEN 变体，也不追求做出一个成熟的 multiscale solver。

# **1. 调整后的研究定位：Static MCNF 为主体，TV-MCNF 为 extension**

论文的贡献层级应明确区分：

## **Main thesis — Static MCNF**

**核心研究贡献**

History-free congestion-aware warm start

- MWU-like 分批路由
- Congestion-penalized shortest paths
- Primal flow initialization
- Dual potential initialization
- GPU 实现与加速评估
- Ablation、warm-start 参数与性能分析

## **Extension — TV-MCNF**

**中期报告之后的扩展研究**

- 将 static warm-start 适配到 Standard TEN
- 验证时间展开网络上的初始化有效性
- 尝试 CTEN coarse-to-fine initialization
- 探索 primal–dual state transfer 和低成本 repair
- 验证不同时间尺度下的端到端收益

这样整个硕士论文仍然围绕一个统一主题：

**Warm-start acceleration for MCNF optimization。**

Static MCNF 与 TV-MCNF 是同一研究主题下的两种问题形态，而不是两篇独立论文拼接：

- Static MCNF：证明 warm-start 方法的有效性、性能与机制；
- TV-MCNF：验证方法对具有时空结构的扩展问题的适应能力，并初步探索跨尺度初始化。

TV-MCNF 的成果即使只有初步实验，也不会影响 thesis 主体完整性。

# **2. TV-MCNF 部分只保留两个核心研究问题**

我建议将原来的 4 个 RQ 压缩为 2 个。避免把研究分散到太多独立方向。

## **RQ-T1：现有 warm-start 能否直接迁移到 TEN？**

将原本针对 static MCNF 的 warm-start 迁移至 Standard TEN，验证：

- 拥塞感知分批路由能否在时空弧上有效；
- Primal initialization 是否能减少 PDHG iterations；
- Dual initialization 在 time-expanded graph 上是否依然有价值；
- 相比 cold-start，端到端运行时间是否仍有收益。

这是最重要的 TV-MCNF 实验，因为它直接回答**现有研究方法的迁移性**。

## **RQ-T2：粗时间尺度初始化能否进一步降低 TEN 求解成本？**

在 TEN 之外，选取一个或两个 CTEN 粒度：

\\[ G\_{\Delta} \rightarrow \text{coarse solve} \rightarrow \text{lift} \rightarrow G\_{TEN} \\]

探索：

- CTEN 是否能够提供有价值的粗解；
- 如何将 coarse primal–dual state 映射到 TEN；
- lifting 后的初始质量是否值得额外成本；
- coarse-to-fine pipeline 是否有端到端收益。

不要求回答“所有情况下什么时候 repair 最优”这种很大的问题，只需要通过实验判断这个思路**是否有潜力，以及初步的适用边界在哪里**。

# **3. 核心算法只保留一个最小跨尺度创新**

我建议采用 **Minimal Primal–Dual Lift (MPDL)** 作为暂定实验方法名（仅方便内部讨论，最终名称不必保留）。

## **3.1 Pipeline**

## **Minimal coarse-to-fine warm-start**

**① Construct coarse CTEN**

选择固定时间粒度 \\(\Delta\\)，生成较小的 coarse network。

**② Coarse initialization + limited PDHG**

运行已有 MWU-like routing warm start；可选少量 PDHG refinement，避免将 coarse problem 求得过精。

**③ Primal–dual transfer**

将 coarse primal flow 映射至 fine TEN，将 coarse dual state 映射至 fine-scale 初始状态。

**④ Lightweight feasibility check / optional repair**

计算 initial violations；仅做简单 repair，不引入额外的完整优化器。

**⑤ Fine-scale PDHG**

在 Standard TEN 上运行 PDHG，评估 initialization quality 与 end-to-end performance。

## **3.2 Primal lifting：优先简单、可解释**

初期先采用**时间映射 + 流量分配**，不必立即实现复杂的 path decomposition。

假设 coarse temporal arc 对应 fine temporal interval：

\\[ [t,t+\Delta] \\]

coarse flow \\(x^c\\) 将映射到该 interval 内对应的 fine arcs：

\\[ x^f\_{e,\tau} = \alpha\_{e,\tau}x^c\_{e,t} \\]

其中：

\\[ \sum\_{\tau\in\mathcal I(t)}\alpha\_{e,\tau}=1 \\]

最简单的方式是 uniform distribution，或者根据 fine arc transit time、可行时间等进行分配。

但要注意，这个映射只有在 coarse arc 与 fine arcs 的流量语义一致、对应关系清楚时才可使用；不能无条件地对所有弧均匀拆分。

如果直接映射产生 flow conservation violation，先统计，不要一开始就构建复杂 repair optimization。

最重要的：不要为了证明 lift 可行而额外求解一个规模接近 fine MCNF 的完整优化问题，否则 coarse-to-fine 的加速意义很容易消失。

## **3.3 Dual lifting：只保留一个低成本方案**

对 coarse dual potential：

\\[ \pi^c\_{v,\theta} \\]

映射至 fine time layer \\(t\\)：

\\[ \pi^f\_{v,t}=\pi^c\_{v,\theta(t)} \\]

也就是 nearest-layer mapping / piecewise constant transfer。

先不开发：

- Dual potential smoothing；
- Fine-scale shortest-path reconstruction；
- 专门的 dual optimization；
- 多种 interpolation 方案。

先回答最基础的问题：

> 粗尺度的 dual information 是否可以直接为 fine-scale PDHG 提供比 cold start 更有价值的初始状态？

如果初步结果很好，再考虑一个更复杂的 reconstruction 作为增强实验；如果效果不佳，就不再投入。

# **4. 实验设计压缩为一张主矩阵 + 两个 ablation**

这是我认为 2–3 个月内最值得完成的实验规模。

## **4.1 主实验：Warm-start 与 temporal granularity 对比**

统一在同一个 fine TEN target instance 上评估最终 solution quality。

| Method | Representation            | Initialization               | 目的                              |
| ------ | ------------------------- | ---------------------------- | ------------------------------- |
| B0     | TEN                       | Cold PDHG                    | 原始 solver baseline              |
| B1     | TEN                       | Static warm-start adaptation | 直接迁移 baseline                   |
| B2     | CTEN-\\(\Delta_1\\)       | Cold PDHG                    | 较粗网络的独立求解 baseline              |
| B3     | CTEN-\\(\Delta_1\\)       | Warm-start                   | coarse network 上 warm-start 的效果 |
| B4     | CTEN-\\(\Delta_1\\) → TEN | Primal lift                  | 跨尺度 primal transfer             |
| B5     | CTEN-\\(\Delta_1\\) → TEN | Primal + dual lift           | 最小主方法                           |

其中 \\(\Delta_1\\) 不要一开始就选很多。先选一个有代表性的粒度，比如 temporal horizon 为 \\(T\\) 时，coarse layers 大约为 fine layers 的 \\(1/5\\) 到 \\(1/10\\)，再根据实际 transit-time distribution、容量变化和需求释放时刻调整。

### **如果时间允许，再增加第二个&#x20;**\\(\Delta\\)

| Method | 作用                                            |
| ------ | --------------------------------------------- |
| B6     | CTEN-\\(\Delta_2\\) → TEN, primal + dual lift |

这个实验可以判断粗粒度的程度是否会影响 transfer quality 与 total runtime 的关系。

我不建议在 2–3 个月里同时系统测试 \\(\Delta=2,5,10,20,50\\)，更不建议将 critical-time CTEN 纳入必做主矩阵。

## **4.2 Ablation A：Primal vs. Dual transfer**

在固定 coarse granularity 下：

| Variant | Primal | Dual |
| ------- | ------ | ---- |
| Cold    | –      | –    |
| P-only  | ✓      | –    |
| D-only  | –      | ✓    |
| P+D     | ✓      | ✓    |

这四组是最有价值的 ablation。

它可以回答：

- coarse flow structure 是否本身有价值？
- dual transfer 是否单独有效？
- dual information 是否与 primal flow 形成 synergy？
- 是否只有 primal transfer 就已经足够？

相比开发三种 dual reconstruction，先把这四组做完整更有意义。

## **4.3 Ablation B：Repair 是否值得？**

只需要：

| Variant | Repair             |
| ------- | ------------------ |
| R0      | None               |
| R1      | Lightweight repair |

Repair 仅针对最明显的 violation 做简单处理，例如局部流量重分配、删除/调整超容量部分后 reroute，或其他低成本修复策略。

记录：

- Repair time；
- Repair 前后 primal residual；
- Capacity violation；
- Repair 前后 PDHG iteration count；
- Fine-scale solve time；
- Total runtime。

先不要做 full optimization-based repair。除非 R0 的初始可行性非常差，而且 R1 有明显收益，否则 repair 就保持简单。

# **5. Critical-time CTEN：保留，但降级为 optional**

之前计划中 Critical-time CTEN 与 Δ-CTEN 被放在同等地位，我认为这对现在的时间预算不合理。

目前我建议：

Required

**Standard TEN**

完整 baseline + static warm-start adaptation。

Required

**Fixed-Δ CTEN**

选 1–2 个粒度，构建 coarse network，运行 coarse warm-start / solve。

Optional

**Critical-time CTEN**

如果时间充足，直接利用 synthetic instance 中预先生成的 event timestamps 构造 event-based network。先不研究 general critical-time extraction algorithm。

为什么我建议把 critical-time CTEN 降级？

因为它可能引入一个独立的技术工作量：

- 如何定义 critical times；
- 不同 event 如何影响 transit arc、capacity、demand；
- 关键时间点之间是否需要 additional interpolation；
- 如何保证时空网络的 flow conservation 和 deadline semantics；
- 如何适配既有的 static warm-start routing。

这些问题本身可能就足以构成一个新的研究项目。

对于 thesis extension，目前不需要回答“哪一种 CTEN 是最佳 condensed representation”，只需要利用 CTEN 作为一种 coarse-scale source，验证跨尺度 warm-start 是否值得。

# **6. 2–3 个月的执行计划**

建议采用 8–10 周的计划，但不是严格串行。重点是尽早得到 TEN warm-start 的结果，再决定跨尺度投入。

## **Research roadmap · 8–10 weeks**

W1–2

**TV-MCNF formulation + TEN implementation**

- 明确 flow-over-time 语义
- Transit / waiting arcs
- Commodity demand release / arrival deadline
- TEN MCNF-QP formulation
- 验证小实例的 flow conservation 和 objective

Deliverable: Correct TEN model + executable PDHG baseline

W3–4

**Static warm-start adaptation**

- 将现有 routing warm-start 迁移到 TEN
- 时空 arc load accumulation
- Temporal congestion penalty
- Primal / dual initialization
- Cold vs. warm 对比

Deliverable: RQ-T1 完整结果，决定 extension 是否值得继续

Checkpoint

**Go / No-go decision**

如果 TEN warm-start 的基础实现、性能分析和数据生成尚未稳定，优先补齐它，不进入 CTEN lift。若基础工作顺利，再启动跨尺度扩展。

W5–6

**CTEN construction + coarse solve**

- 固定一个 Δ
- 构造 coarse temporal graph
- Warm / cold coarse solve
- 记录 network construction 与 solver time
- Primal–dual transfer

Deliverable: 最小可运行 coarse-to-fine pipeline

W7

**Lift + repair experiment**

- Primal-only / dual-only / primal-dual
- No repair / lightweight repair
- 初始 residual、violations、PDHG iteration、runtime

Deliverable: 核心 ablation

W8–9

**Benchmark + sensitivity**

- 2–3 类 synthetic temporal patterns
- 1–2 个 Δ
- Scaling analysis
- 端到端 runtime breakdown

Deliverable: 汇总主结果 + 适用边界

W10

**Write-up + research report integration**

- 整理 TV-MCNF extension
- 明确 negative / inconclusive results
- 与 static MCNF main contribution 衔接
- Future work 收敛

Deliverable: 可纳入 thesis 的 extension chapter / 中期后研究报告

如果只有 8 周，建议直接砍掉 W8–9 中的 scaling / sensitivity 深挖和 critical-time CTEN，把时间留给正确性、fair comparison 与最终论文写作。

# **7. 最终成果应该长什么样？**

你不需要 2–3 个月后拿出一个成熟的 TV-MCNF solver。合理的阶段性成果应该是：

### **必须有的结果**

- TEN formulation 与 GPU PDHG 成功运行。
- Static warm-start 在 TEN 上完成适配。
- Warm vs. cold 对比，证明迁移是否有效。
- Primal / dual initialization 至少完成基本 ablation。
- TEN 与 CTEN 的 network size、solve time、final quality 有比较。

### **有价值的加分结果**

- coarse primal–dual transfer 能减少 fine-scale PDHG iterations；
- coarse-to-fine pipeline 在部分场景取得端到端 speedup；
- repair 仅在一定 violation 范围内值得做；
- 不同 temporal granularity 对 warm-start effectiveness 有不同影响。

### **即使没有也不影响 thesis 主体完整性**

- Critical-time CTEN；
- 通用 adaptive time partitioning；
- 最优 repair policy；
- 精确或理论保证的 lifting；
- 对任意 TV-MCNF 的最优性加速保证；
- Multi-level hierarchy；
- 大规模真实交通/通信网络 benchmark。

这些应该明确列为 future work，而不是变成当前必须完成的任务。

# **8. 论文结构上如何安排？**

考虑到 TV-MCNF 只是中期报告后开展的延伸，我不建议让 thesis 目录被 TV-MCNF 反客为主。

例如：

## **建议的 thesis 结构**

**Chapter 1 — Introduction**

MCNF optimization 的计算挑战、warm-start motivation、研究目标

**Chapter 2 — Background and Related Work**

MCNF、PDHG、warm-start、GPU optimization、动态网络流

**Chapter 3 — History-Free Congestion-Aware Warm Start for Static MCNF**

MWU-like routing heuristic、primal–dual initialization、GPU implementation、算法设计

**Chapter 4 — GPU Optimization and Experimental Evaluation for Static MCNF**

Benchmark、性能分析、Ablation、warm-start 参数、与 MPAX 等比较

Chapter 3–4 构成 thesis 主体。

**Chapter 5 — Preliminary Extension to Time-Varying MCNF**

- TEN formulation
- Warm-start adaptation
- Preliminary coarse-to-fine transfer
- Limited benchmark and results

**Chapter 6 — Conclusion and Future Work**

总结 static MCNF 的核心贡献，讨论 TV-MCNF 扩展、时间粒度与跨尺度初始化的后续研究。

Chapter 5 不需要和 Chapter 3–4 等篇幅。它可以是一个完整但规模适中的 extension chapter，甚至根据实际成果，定位为 exploratory study。

# **9. 我认为现在最合理的研究取舍**

把研究优先级重新排序：

| 优先级 | 工作                                     | 投入          |
| --- | -------------------------------------- | ----------- |
| P0  | Standard TEN formulation 与 correctness | 必须          |
| P0  | Static warm-start 迁移到 TEN              | 必须          |
| P0  | TEN cold vs warm 完整对比                  | 必须          |
| P1  | 一个 fixed-\\(\Delta\\) CTEN             | 必须，控制规模     |
| P1  | Primal + dual lifting                  | 核心探索创新      |
| P1  | Lift 后 initial residual / violation 评估 | 必须          |
| P1  | End-to-end runtime comparison          | 必须          |
| P2  | Lightweight feasibility repair         | 简单 ablation |
| P2  | 第二个 \\(\Delta\\)                       | 视时间而定       |
| P3  | Critical-time CTEN                     | 有余力再做       |
| P3  | Adaptive granularity / multi-level     | Future work |

**我的建议是，实际开发时甚至不要提前承诺一定做完整的 primal-dual lifting。** 先完成 TEN warm-start adaptation，确认模型、GPU kernel、PDHG 与实验流程都稳定。然后 CTEN 只选一个粒度，尝试 coarse primal transfer，再加入 dual transfer。这个顺序能够确保每一步都留下可独立交付的结果。

对于你当前的 thesis，TV-MCNF 最理想的成果不是另一个庞大的新方法，而是一个有说服力的 extension：

> 现有 history-free congestion-aware warm-start 不仅适用于静态 MCNF，还可以适配时空展开的网络流模型；进一步地，粗粒度时间网络所提供的优化状态具有一定跨尺度迁移价值，且通过初步实验揭示了迁移质量、修复成本与端到端加速之间的关系。

这样，2–3 个月的工作就有清晰的技术主线、关键实验和可交付成果，同时保留未来继续深挖 TV-MCNF 的空间。它不会挤占 static MCNF 已经形成的主要研究贡献，也不会把毕业论文拖进一个过大且风险难控的新方向。

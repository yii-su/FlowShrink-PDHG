# TV-MCNF：时变多商品最小成本流

本文给出有限离散时域上的凸 TV-MCNF-QP，包含时变弧成本、时变共享容量、时变需求、运输时间、截止时间和未满足需求惩罚。流量可拆分，允许部分需求不交付。初始版本没有等待弧或库存变量，因此流量不能在节点暂存。

## 1. 建模选择与约定

### 1.1 与 static MCNF 代码一致的符号和排列

物理网络为有向图 \(G=(V,E)\)，节点数 \(N=|V|\)，弧数 \(M=|E|\)，商品数 \(K\)。弧 \(e\) 的起点、终点分别是 \(u_e,v_e\)。离散状态时刻为 \(t=0,\ldots,H\)，\(H\) 为最后可到达时刻；容量对应 \(H\) 个时间槽 \([\theta,\theta+1)\)，\(\theta=0,\ldots,H-1\)。

在 PDHG/rapdhg_warm_start.py 中，每条弧的关联矩阵列在源点取 \(-1\)，在汇点取 \(+1\)，所以 \(Ax\) 表示净流入。静态商品 \(k\) 的向量为
\[
 f_k(v)=
 \begin{cases}
 -1,&v=s_k,\\
 +1,&v=q_k,\\
 0,&\text{otherwise},
 \end{cases}
\]
其中 \(s_k\) 是源点，\(q_k\) 是目的地。约定是 **source = \(-1\)，destination = \(+1\)**。

静态实现把流量看作 \(M\times K\) 矩阵，按 PyTorch 默认行优先 reshape(M*K) 展平，索引为
\[
 \operatorname{index}(e,k)=eK+k.
\]
时变模型按“弧优先、需求批次次之”排列。令批次数为 \(Q\)，某时刻的稠密流量块按 \(M\times Q\) 展平，索引为 \(eQ+q\)。当每个商品只有一个批次时，\(Q=K\)，排列退化为 static MCNF 的 \(eK+k\)。

### 1.2 时变需求批次

商品 \(k\) 的需求释放时刻集合为 \(\mathcal R_k\subseteq\{0,\ldots,H\}\)。每个批次记为 \(q=(k,r)\)，其中 \(r\in\mathcal R_k\)，批次数 \(Q=|\mathcal Q|\)。批次 \(q\) 的源点和目的地分别为 \(s_q=s_k\)、\(q_q=q_k\)，释放时刻为 \(r_q=r\)，需求量为 \(d_q\ge0\)，截止时刻为 \(D_q\in\{r_q,\ldots,H\}\)。

因此随时间变化的需求表示为一组“商品—释放时刻”批次，每批独立遵守其截止时间。若每个时刻都有需求，取 \(\mathcal R_k=\{0,\ldots,H\}\)。时段需求需先约定在时段开始还是结束释放；本模型按时刻 \(r\) 释放。

### 1.3 直接给定弧-商品运输时间

令弧 \(e\) 对商品 \(k\) 的离散运输时间为整数 \(\tau_{e,k}\ge1\)，初始版本中它不随出发时刻变化。弧成本和运输时间是不同参数：成本进入目标函数，运输时间决定流量何时到达下一个节点。

直接生成并给定弧-商品离散运输时间矩阵
\[
 T^{\mathrm{tr}}=[\tau_{e,k}]\in\mathbb Z_{\ge1}^{M\times K}.
\]
它允许同一弧对不同商品有不同运输时间，不通过弧长和商品速度计算。弧成本和运输时间分别作为独立输入。若以后考虑运输时间随出发时刻变化，可扩展为 \(\tau_{e,k,t}\)；本模型中 \(\tau_{e,k}\) 固定。

## 2. 完整标量形式

### 2.1 变量与可行时间展开弧

对批次 \(q=(k,r_q)\)，允许的弧-出发时刻集合为
\[
 \mathcal A_q=\{(e,t):e\in E,\ t\in\{0,\ldots,H\},\
                         t+\tau_{e,k}\le H\}.
\]
变量 \(x_{e,q,t}\ge0\) 表示批次 \(q\) 在时刻 \(t\) 从弧 \(e\) 出发的流量；它从状态 \((u_e,t)\) 离开，在 \((v_e,t+\tau_{e,k})\) 到达。可以预先删去从释放状态不可达或无法在截止时间前到达目的地的弧。

令 \(\mathcal T_q=\{r_q,\ldots,D_q\}\)。变量 \(y_{q,t}\ge0\) 表示批次 \(q\) 在时刻 \(t\) 到达目的地并完成交付的流量，\(t\in\mathcal T_q\)。\(X_q\) 是总交付量，\(0\le X_q\le d_q\)。只为截止时间内的 \(t\) 定义 \(y_{q,t}\)，从而实施 deadline constraint。

### 2.2 时空流守恒

对所有批次 \(q=(k,r_q)\)、节点 \(v\in V\) 和时刻 \(\theta=0,\ldots,H\)，令未定义的 \(y_{q,\theta}=0\)，并令不存在的入弧项不参与求和：
\[
\begin{aligned}
&\sum_{\substack{e:\ v_e=v\\(\,e,\theta-\tau_{e,k}\,)\in\mathcal A_q}}
  x_{e,q,\theta-\tau_{e,k}}
-\sum_{\substack{e:\ u_e=v\\(e,\theta)\in\mathcal A_q}}
  x_{e,q,\theta}\\
&\qquad=-\mathbf 1[v=s_q,\theta=r_q]X_q
       +\mathbf 1[v=q_q]y_{q,\theta}.
\end{aligned}
\tag{1}
\]
左侧是净流入，与静态关联矩阵的符号相同。源点在释放时刻产生净流出 \(X_q\)，目的地在交付时刻吸收 \(y_{q,\theta}\)。对每个批次，对所有状态的等式求和可得
\[
 \sum_{t\in\mathcal T_q}y_{q,t}=X_q.
\tag{2}
\]
由于 (1) 覆盖每个批次的所有时空节点，且没有节点库存或跨时刻等待流量，运输弧在全局求和时正负抵消，式 (2) 必然成立。它只是由守恒推出的交付量恒等式，**不显式加入优化约束或 PDHG 算子**。要求 \(s_q\ne q_q\)。

没有等待弧意味着状态 \((v,t)\) 的流量不能停留到 \((v,t+1)\)；只有在运输弧的实际到达时刻，流量才能继续离开节点。这就是初始模型的 no-backlog/no-inventory 约束。

### 2.3 在途占用容量与目标

弧容量的最小变化单位是一个 TEN 时间槽。若批次 \(q=(k,r_q)\) 的流量 \(x_{e,q,t}\) 在时刻 \(t\) 从弧 \(e\) 出发，则它在半开区间 \([t,t+\tau_{e,k})\) 占用弧 \(e\)，即占用时间槽 \(t,t+1,\ldots,t+\tau_{e,k}-1\)；到达时刻不再占用该弧。因此弧 \(e\) 在时间槽 \(\theta\) 的容量为 \(c_{e,\theta}\ge0\)，并汇总所有在该槽仍处于弧上的流量：
\[
 \sum_{q=(k,r_q)\in\mathcal Q}
 \sum_{t:\,(e,t)\in\mathcal A_q,\ t\le\theta<t+\tau_{e,k}}
 x_{e,q,t}\le c_{e,\theta},
 \qquad e\in E,\quad \theta=0,\ldots,H-1.
\tag{3}
\]
因此在途流量会挤压未来可用容量。例如流量 5 在 \(t\) 出发、运输时间至少为 3 时，它同时计入 \(t,t+1,t+2\) 三个容量行；若 \(c_{e,t+2}=3\)，该方案不可行。

令 \(p_{e,t}\ge0\) 为时刻 \(t\) 使用弧 \(e\) 的单位线性成本，\(w_q>0\) 为批次的未交付惩罚权重。完整模型为
\[
\begin{aligned}
\min_{x,X,y}\quad
 &\sum_{q\in\mathcal Q}w_q(X_q-d_q)^2
  +\sum_{q\in\mathcal Q}\sum_{(e,t)\in\mathcal A_q}p_{e,t}x_{e,q,t}\\
\text{s.t.}\quad
 &\text{时空流守恒 }(1),\\
 &\sum_{q=(k,r_q)\in\mathcal Q}
   \sum_{t:\,(e,t)\in\mathcal A_q,\ t\le\theta<t+\tau_{e,k}}
   x_{e,q,t}\le c_{e,\theta},
       &&e\in E,\ \theta=0,\ldots,H-1,\\
 &0\le X_q\le d_q,
       &&q\in\mathcal Q,\\
 &x_{e,q,t}\ge0,
       &&q\in\mathcal Q,\ (e,t)\in\mathcal A_q,\\
 &y_{q,t}\ge0,
       &&q\in\mathcal Q,\ t\in\mathcal T_q.
\end{aligned}
\tag{TV-MCNF-QP}
\]
二次项惩罚未交付量 \(d_q-X_q\)，线性项累计运输成本。目标是凸二次函数，约束是线性的，故该模型为凸 QP。

## 3. 矩阵-向量形式

### 3.1 向量排列和时空关联算子

令 \(\mathcal I_x=\{(e,q,t):q=(k,r_q),\ (e,t)\in\mathcal A_q\}\) 为可行流量变量索引集。数学向量 \(x\) 仅包含这些可行分量，按 \((t,e,q)\) 排列。实现时也可像 static MCNF 一样存储每时刻的 \(M\times Q\) 稠密块，索引 \(eQ+q\)，但必须将不可行位置固定为零（掩码），而不是优化变量。若每商品一个批次，则同一时刻块索引退化为 \(eK+k\)。

把时间展开节点写为 \(\mathcal V_H=V\times\{0,\ldots,H\}\)，\(L=N(H+1)\)。定义 \(B\in\mathbb R^{LQ\times|\mathcal I_x|}\)。每列对应一个 \((e,q,t)\)，在需求批次 \(q\) 的行 \((u_e,t)\) 处为 \(-1\)，在行 \((v_e,t+\tau_{e,k})\) 处为 \(+1\)，其他元素为零。因此 \(Bx\) 是每个批次、每个时空节点的净流入。

定义源点映射 \(S\in\mathbb R^{LQ\times Q}\)：第 \(q\) 列在批次 \(q\) 的状态 \((s_q,r_q)\) 对应行取 \(+1\)。定义目的地映射 \(D\in\mathbb R^{LQ\times|\mathcal I_y|}\)，其中 \(\mathcal I_y=\{(q,t):t\in\mathcal T_q\}\)，列 \((q,t)\) 在批次 \(q\) 的状态 \((q_q,t)\) 对应行取 \(+1\)。令 \(y\) 按 \((q,t)\) 排列。于是守恒式写为
\[
 Bx+SX-Dy=0.
\tag{4}
\]
符号可核对为：源点净流入 \(-X_q\)，目的地净流入 \(+y_{q,t}\)。

### 3.2 容量矩阵、成本向量

定义 \(C\in\mathbb R^{MH\times|\mathcal I_x|}\)，每行对应弧-时间槽 \((e,\theta)\)，其中 \(\theta=0,\ldots,H-1\)。对列 \((e',q,t)\)，其中批次 \(q\) 属于商品 \(k\)，令
\[
 C_{(e,\theta),(e',q,t)}
 =\mathbf 1[e'=e]\mathbf 1[t\le\theta<t+\tau_{e',k}].
\]
令 \(c\) 按 \((\theta,e)\) 排列，容量约束为
\[
 Cx\le c.
\tag{5}
\]
若使用稠密时间块，容量行索引可取 \(\theta M+e\)；每一行聚合该时间槽仍在途的流量。

令 \(p^{\mathrm{time}}_{(e,q,t)}=p_{e,t}\)，即每个商品批次在相同时变弧上的单位成本相同。定义 \(d=(d_q)\)、\(w=(w_q)\)。

### 3.3 QP 和适用于 PDHG 的分裂

令 \(z=(x,X,y)\)，\(Q_X=2\operatorname{diag}(w)\succeq0\)。目标可写为
\[
 \min_z\quad
 \frac12(X-d)^\top Q_X(X-d)+(p^{\mathrm{time}})^\top x.
\tag{6}
\]
约束为
\[
\begin{aligned}
 Bx+SX-Dy&=0,\\
 Cx&\le c,\\
 x&\ge0,\quad y\ge0,\quad 0\le X\le d.
\end{aligned}
\tag{7}
\]
这是完整的矩阵-向量形式。

PDHG 可使用
\[
 K=
 \begin{bmatrix}
 B&S&-D\\
 C&0&0
 \end{bmatrix},\qquad
 f(z)=\tfrac12(X-d)^\top Q_X(X-d)
 +(p^{\mathrm{time}})^\top x
 +\delta_{\{x\ge0,\ y\ge0,\ 0\le X\le d\}}(z),
\]
\[
 g(a,b)=\delta_{\{0\}}(a)
 +\delta_{(-\infty,c]}(b),
 \qquad \min_z f(z)+g(Kz).
\tag{8}
\]
其中 \(\delta_{\mathcal C}\) 是集合 \(\mathcal C\) 的指示函数。\(f,g\) 都是闭凸函数，二次项半正定，因此可放入现有 PDHG 框架。容量算子 \(C\) 使不同时刻出发的流量耦合；现有 static PDHG 按单弧容量做原始变量投影的实现不能直接复用。采用上述分裂时，容量约束由 \(Cx\le c\) 的对偶近端处理，而原始流量近端仅需处理线性成本、非负性和交付量二次惩罚。

**实现摘要：**关联算子保持源点 \(-1\)、目的地 \(+1\) 的净流入约定；固定时刻块按弧、批次排列，兼容静态 \(eK+k\) 索引；容量对每个弧-时间槽 \((e,\theta)\) 汇总所有覆盖该时间槽的在途批次；截止时间通过允许的交付变量 \(y_{q,t}\) 表达；初始模型没有等待弧或库存变量，因此不显式加入 \(Ry=X\)。

## 4. 引入新对偶变量，与 static 的投影不同

static MCNF 的每条弧容量约束只涉及该弧上的商品流量，代码可在每次原始更新后将 \(M\times K\) 流量块逐弧投影到非负单纯形（`proj`）。TV-MCNF 中一个出发流量变量会进入它在途期间的多个时间槽容量行；多个出发时刻也会共同进入同一容量行。因此容量约束应通过算子 \(C\) 和新的容量对偶变量处理，不能把 static 的逐弧投影直接套用到每个时间槽。

### 4.1 鞍点形式与松弛后的目标

令 \(\nu\in\mathbb R^{LQ}\) 为时空流守恒等式的对偶变量，令 \(\lambda\in\mathbb R^{MH}_+\) 为弧-时间槽容量约束的对偶变量。对给定原始变量 \(z=(x,X,y)\)，拉格朗日函数为
\[
\begin{aligned}
\mathcal L(z,\nu,\lambda)={}&
 \tfrac12(X-d)^\top Q_X(X-d)+(p^{\mathrm{time}})^\top x\\
 &+\nu^\top(Bx+SX-Dy)+\lambda^\top(Cx-c),
 \qquad \lambda\ge0,
\end{aligned}
\tag{9}
\]
其中原始变量仍满足 \(x\ge0\)、\(y\ge0\)、\(0\le X\le d\)。等价的松弛鞍点问题是
\[
 \min_{x\ge0,\,y\ge0,\,0\le X\le d}
 \max_{\nu\in\mathbb R^{LQ},\,\lambda\ge0}
 \mathcal L(x,X,y,\nu,\lambda).
\tag{10}
\]
这里“松弛”是指用拉格朗日对偶化将容量不等式纳入 PDHG；没有改变原目标，也没有加入罚参数。对固定的原始变量，关于 \(\nu\) 的上确界仅在满足守恒等式时有限，关于 \(\lambda\ge0\) 的上确界仅在满足容量约束时有限。该鞍点形式与式 (8) 的算子分裂相同，适合直接实现 primal-dual 更新。

对式 (8) 的 \(g\)，其共轭函数及对偶近端为
\[
 g^*(\nu,\lambda)=c^\top\lambda+\delta_{\mathbb R^{MH}_+}(\lambda),
 \qquad
 \operatorname{prox}_{\Sigma g^*}(\nu_0,\lambda_0)
 =\bigl(\nu_0,\max(\lambda_0-\Sigma_\lambda c,0)\bigr).
\]

### 4.2 PDHG 更新与近端算子

给定对角原始步长矩阵 \(T_x,T_X,T_y\) 和对偶步长矩阵 \(\Sigma_\nu,\Sigma_\lambda\)，令上划线变量表示外推点。一次更新可按下列顺序计算：
\[
\begin{aligned}
\nu^{+}&=\nu+\Sigma_\nu(B\bar x+S\bar X-D\bar y),\\
\lambda^{+}&=\Pi_{\mathbb R^{MH}_+}
 \bigl(\lambda+\Sigma_\lambda(C\bar x-c)\bigr),
\end{aligned}
\tag{11}
\]
随后计算原始变量。令 \(g_x=B^\top\nu^++C^\top\lambda^+\)、\(g_X=S^\top\nu^+\)、\(g_y=-D^\top\nu^+\)，则
\[
\begin{aligned}
x^+&=\Pi_{\mathbb R^{|\mathcal I_x|}_+}
 \left(x-T_x(g_x+p^{\mathrm{time}})\right),\\
X^+&=\Pi_{[0,d]}
 \left((I+T_XQ_X)^{-1}
       \left[X-T_Xg_X+T_XQ_Xd\right]\right),\\
y^+&=\Pi_{\mathbb R^{|\mathcal I_y|}_+}
 \left(y-T_yg_y\right)
 =\Pi_{\mathbb R^{|\mathcal I_y|}_+}
 \left(y+T_yD^\top\nu^+\right).
\end{aligned}
\tag{12}
\]
式 (12) 中 \(X\) 的近端按分量可写为
\[
 X_q^+=\operatorname{clip}_{[0,d_q]}\!\left(
 \frac{X_q-(T_X)_q(S^\top\nu^+)_q+2(T_X)_qw_qd_q}
      {1+2(T_X)_qw_q}\right).
\tag{13}
\]
按选定的外推参数 \(\rho\) 更新
\[
 (\bar x^+,\bar X^+,\bar y^+)
 =(x^+,X^+,y^+)+\rho\bigl((x^+,X^+,y^+)-(x,X,y)\bigr),
\tag{14}
\]
并令当前变量取加号更新值。若使用标量步长，以上矩阵可分别取 \(T_x=\tau_x I\)、\(T_X=\tau_X I\)、\(T_y=\tau_y I\)、\(\Sigma_\nu=\sigma_\nu I\)、\(\Sigma_\lambda=\sigma_\lambda I\)。令 \(T=\operatorname{diag}(T_x,T_X,T_y)\)、\(\Sigma=\operatorname{diag}(\Sigma_\nu,\Sigma_\lambda)\)，标准充分步长条件为 \(\|\Sigma^{1/2}\widetilde K T^{1/2}\|_2<1\)。实际实现可用不同的 primal/dual 标量或对角预条件，但需对扩展后的 \(\widetilde K\) 检查此条件。

### 4.3 矩阵乘法与对角预条件实现提示

容量对偶更新只需稀疏累加。对每条可行变量 \((e,q,t)\)，\((Cx)_{e,\theta}\) 将 \(x_{e,q,t}\) 加到所有满足 \(t\le\theta<t+\tau_{e,k}\) 的容量槽；反向乘法 \((C^\top\lambda)_{e,q,t}\) 则对同一组槽的 \(\lambda_{e,\theta}\) 求和。无需显式存储稠密 \(C\)，可以按弧和出发时刻的覆盖区间构造稀疏索引或 scatter/gather 算子。所有容量向量和对偶量按文档约定的 \((\theta,e)\) 顺序排列。

若使用基于行列绝对值和的对角预条件，可对扩展算子
\[
 \widetilde K=\begin{bmatrix}B&S&-D\\C&0&0\end{bmatrix}
\]
计算：守恒对偶行的和为对应时空节点关联的可行出发弧数与到达弧数之和，再加源点映射 \(S\) 或交付映射 \(D\) 在该行上的非零数；容量对偶行的和为覆盖该弧-时间槽的可行出发变量数。原始列的和为：每个流量列在 \(B\) 中的两个端点非零数加其覆盖的容量槽数 \(\tau_{e,k}\)（在时域边界处按实际纳入 \(C\) 的槽计数），每个 \(X_q\) 列在 \(S\) 中为 1，每个 \(y_{q,t}\) 列在 \(D\) 中为 1。可按非零行列和的倒数构造步长，并对零行单独置零或跳过；对当前实现的标量残差平衡策略，也可先用安全的全局算子范数估计配合标量步长。

收敛监测至少应同时包含守恒残差 \(\|Bx+SX-Dy\|\)、容量违反量 \(\|\max(Cx-c,0)\|\)，以及包含 \(C^\top\lambda\)、\(B^\top\nu\)、\(S^\top\nu\)、\(-D^\top\nu\) 的原始最优性残差。仅监测静态代码中的流守恒残差会漏掉 TV 容量可行性。静态 warm start 可映射到兼容的时间展开变量作为初值；初始化方式不改变上述容量对偶更新。

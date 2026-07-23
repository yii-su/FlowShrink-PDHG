import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import math
import torch
import torch._dynamo
import numpy as np
import time

import FlowShrink.utils as utils
import FlowShrink.shortest_paths_gpu as ws
torch._dynamo.config.suppress_errors = True  # type: ignore # 避免一些无关警告

class MCNFPDHGWARMSTART:
    def __init__(self, dtype=torch.float64, device="cuda:0"):
        self.device = torch.device(device)
        self.dtype = dtype
        self.weight_update_scaling=torch.tensor(0.4,device=self.device)
        self.W_adj = None
        
    def _numpy_dtype(self):
        if self.dtype == torch.float64:
            return np.float64
        return np.float32

    def create_data(self, num_nodes, k, num_commodities, seed=1, scale=300.0):
        self.N = num_nodes
        self.K = num_commodities
        device = self.device
        dtype = self.dtype
        npdtype = self._numpy_dtype()

        # adjacency and incidence
        W_adj = utils.create_base_network(self.N, k, seed)
        W_adj = utils.ensure_weak_connectivity(W_adj, seed)
        A_inc_np, p_np = utils.adjacency_to_incidence(W_adj)  # (N, M)
        commodities = utils.create_commodities(W_adj, self.K, 10.0, seed)
        self.W_adj = torch.tensor(W_adj, dtype=dtype, device=device)
        del W_adj

        # capacities
        c_np = utils.generate_capacity_constraints(
            A_inc_np, commodities, 1.0, 5.0, seed=seed
        )
        self.c = torch.from_numpy(c_np.astype(npdtype)).to(self.device)
        A_inc = torch.from_numpy(A_inc_np)
        del A_inc_np

        # argmin 找到每列最小值的索引（即 -1 所在的行索引）
        self.edges_src = torch.argmin(A_inc, dim=0).to(device)
        # argmax 找到每列最大值的索引（即 1 所在的行索引）
        self.edges_dst = torch.argmax(A_inc, dim=0).to(device)
        self.M = A_inc.shape[1]
        del A_inc

        # edge cost
        p = torch.from_numpy(p_np.astype(npdtype)).to(self.device)
        del p_np

        # W, d
        W_scale = float(scale)
        # self.W已经乘了W_scale
        self.W = (
            torch.from_numpy(
                utils.generate_weight(self.K, dimtype="vector", seed=seed) * W_scale
            )
            .to(self.device)
            .to(dtype)
        )
        commodity_src = [c[0] for c in commodities]
        commodity_dst = [c[1] for c in commodities]
        demands = [c[2] for c in commodities]
        self.d = torch.tensor(demands, dtype=dtype, device=self.device)
        # tensors used as indices must be long, int, byte or bool tensors
        self.k_src = torch.tensor(commodity_src, dtype=torch.long, device=self.device)
        self.k_dst = torch.tensor(commodity_dst, dtype=torch.long, device=self.device)
        del commodity_src, commodity_dst, demands, W_scale

        # keep p (M) on device
        self.p = p

        # f_mat (N,K) small-ish dense (-1,0,1)
        f_list = []
        for kk in range(self.K):
            f_np = np.zeros(self.N, dtype=npdtype)
            s_idx, t_idx = commodities[kk][0], commodities[kk][1]
            f_np[s_idx] = -1.0
            f_np[t_idx] = 1.0
            f_list.append(torch.from_numpy(f_np))
        self.f_mat = torch.stack(f_list, dim=1).to(self.device)

        return self.N, self.M

    def create_data_from_arrays(
        self,
        adjacency,
        edge_src,
        edge_dst,
        edge_cost,
        edge_capacity,
        commodity_src,
        commodity_dst,
        commodity_demand,
        commodity_weight=None,
        scale=300.0,
        demand_scale=1.0,
        max_commodities=None,
    ):
        """Load an MCNF instance from explicit graph/OD arrays.

        `adjacency` is kept for warm-start graph semantics, while `edge_src` and
        `edge_dst` define the incidence operator edge order used by PDHG.
        All node indices must be zero-based.
        """
        npdtype = self._numpy_dtype()
        dtype = self.dtype
        device = self.device

        adjacency = np.asarray(adjacency, dtype=npdtype)
        edge_src = np.asarray(edge_src, dtype=np.int64)
        edge_dst = np.asarray(edge_dst, dtype=np.int64)
        edge_cost = np.asarray(edge_cost, dtype=npdtype)
        edge_capacity = np.asarray(edge_capacity, dtype=npdtype)
        commodity_src = np.asarray(commodity_src, dtype=np.int64)
        commodity_dst = np.asarray(commodity_dst, dtype=np.int64)
        commodity_demand = np.asarray(commodity_demand, dtype=npdtype)

        if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
            raise ValueError("adjacency must be a square matrix")
        self.N = int(adjacency.shape[0])

        M = edge_src.shape[0]
        if not (edge_dst.shape[0] == edge_cost.shape[0] == edge_capacity.shape[0] == M):
            raise ValueError("edge arrays must have the same length")
        if M == 0:
            raise ValueError("at least one edge is required")
        if np.any(edge_src < 0) or np.any(edge_dst < 0):
            raise ValueError("edge node indices must be non-negative")
        if np.any(edge_src >= self.N) or np.any(edge_dst >= self.N):
            raise ValueError("edge node indices are outside adjacency shape")
        if np.any(edge_cost <= 0.0):
            raise ValueError("edge costs must be positive")
        if np.any(edge_capacity <= 0.0):
            raise ValueError("edge capacities must be positive")

        if max_commodities is not None:
            if max_commodities <= 0:
                raise ValueError("max_commodities must be positive")
            commodity_src = commodity_src[:max_commodities]
            commodity_dst = commodity_dst[:max_commodities]
            commodity_demand = commodity_demand[:max_commodities]
            if commodity_weight is not None:
                commodity_weight = np.asarray(commodity_weight, dtype=npdtype)[
                    :max_commodities
                ]

        K = commodity_src.shape[0]
        if not (commodity_dst.shape[0] == commodity_demand.shape[0] == K):
            raise ValueError("commodity arrays must have the same length")
        if K == 0:
            raise ValueError("at least one commodity is required")
        if np.any(commodity_src < 0) or np.any(commodity_dst < 0):
            raise ValueError("commodity node indices must be non-negative")
        if np.any(commodity_src >= self.N) or np.any(commodity_dst >= self.N):
            raise ValueError("commodity node indices are outside adjacency shape")
        if np.any(commodity_src == commodity_dst):
            raise ValueError("commodity source and destination must differ")

        commodity_demand = commodity_demand * float(demand_scale)
        if np.any(commodity_demand <= 0.0):
            raise ValueError("commodity demands must be positive after scaling")

        if commodity_weight is None:
            commodity_weight = np.ones(K, dtype=npdtype)
        else:
            commodity_weight = np.asarray(commodity_weight, dtype=npdtype)
            if commodity_weight.shape[0] != K:
                raise ValueError("commodity_weight must match commodity count")
        if np.any(commodity_weight <= 0.0):
            raise ValueError("commodity weights must be positive")
        commodity_weight = commodity_weight * float(scale)

        self.K = int(K)
        self.M = int(M)
        self.W_adj = torch.tensor(adjacency, dtype=dtype, device=device)
        self.edges_src = torch.from_numpy(edge_src).to(device=device, dtype=torch.long)
        self.edges_dst = torch.from_numpy(edge_dst).to(device=device, dtype=torch.long)
        self.c = torch.from_numpy(edge_capacity.astype(npdtype)).to(
            device=device, dtype=dtype
        )
        self.p = torch.from_numpy(edge_cost.astype(npdtype)).to(
            device=device, dtype=dtype
        )
        self.W = torch.from_numpy(commodity_weight.astype(npdtype)).to(
            device=device, dtype=dtype
        )
        self.d = torch.from_numpy(commodity_demand.astype(npdtype)).to(
            device=device, dtype=dtype
        )
        self.k_src = torch.from_numpy(commodity_src).to(device=device, dtype=torch.long)
        self.k_dst = torch.from_numpy(commodity_dst).to(device=device, dtype=torch.long)

        f_np = np.zeros((self.N, self.K), dtype=npdtype)
        k_idx = np.arange(self.K)
        f_np[commodity_src, k_idx] = -1.0
        f_np[commodity_dst, k_idx] = 1.0
        self.f_mat = torch.from_numpy(f_np).to(device=device, dtype=dtype)

        return self.N, self.M

    def create_data_from_npz(
        self,
        path,
        scale=300.0,
        demand_scale=1.0,
        max_commodities=None,
    ):
        """Load a converted real-world MCNF dataset saved by scripts/convert_siouxfalls.py."""
        required = {
            "adjacency",
            "edge_src",
            "edge_dst",
            "edge_cost",
            "edge_capacity",
            "commodity_src",
            "commodity_dst",
            "commodity_demand",
        }
        with np.load(path, allow_pickle=False) as data:
            missing = sorted(required.difference(data.files))
            if missing:
                raise ValueError(f"missing arrays in {path}: {missing}")
            commodity_weight = (
                data["commodity_weight"] if "commodity_weight" in data.files else None
            )
            return self.create_data_from_arrays(
                adjacency=data["adjacency"],
                edge_src=data["edge_src"],
                edge_dst=data["edge_dst"],
                edge_cost=data["edge_cost"],
                edge_capacity=data["edge_capacity"],
                commodity_src=data["commodity_src"],
                commodity_dst=data["commodity_dst"],
                commodity_demand=data["commodity_demand"],
                commodity_weight=commodity_weight,
                scale=scale,
                demand_scale=demand_scale,
                max_commodities=max_commodities,
            )

    def pdhg_step_fn(
        self, x_prev, X_prev, Y, x_bar, X_bar, sigma, tau, K, M, overrelax_rho
    ):
        '''
        引入对角预条件的 PDHG 迭代步骤
        传入的 sigma 和 tau 是动态标量，实际步长 = 标量 * 预条件对角阵
        1. Dual Update: Y_new = Y + sigma * (A(x_bar) - S(X_bar))
           - 这里的 A(x_bar) 和 S(X_bar) 分别是线性算子作用于 x_bar 和 X_bar。
           - sigma 是 dual 步长。
        2. Primal Update:
            - v = (x_prev - tau * Aᵀ(Y_new)).reshape(M, K) - tau * p.unsqueeze(1)
            这里 Aᵀ 是 A 的转置算子，作用于 Y_new。
            tau 是 primal 步长。
        3. 计算相对残差，如果满足条件（大于0）则重启（restart）清除动量，即将 x_bar 和 X_bar 直接设置为当前的 x_new 和 X_new。
            否则正常外推
        4. 更新变量并返回，若发生restart，则返回当前迭代数以供外部记录；否则返回 -1 表示正常迭代。
                 
        '''
        
        # dual update,explicit,prox is here
        Y_new = Y + sigma*self.Sigma * (self.A_matvec(x_bar) - self.S_matvec(X_bar))

        # primal update
        # tau_x是综合步长，包含了标量 tau 和 x 变量的预条件 Tx
        tau_x=tau*self.Tx
        v = (x_prev - tau_x * self.AT_matvec(Y_new)).reshape(M, K) - tau_x * self.p.unsqueeze(1)
        # x update as projection
        x_new = self.proj(v, self.c)
        # X update as proximal operator
        # 使用对角预条件TX
        tau_X=tau*self.TX # N,K
        X_new = self.f1_prox(X_prev + tau_X * self.ST_matvec(Y_new), tau_X)
        
        # 外推（动量）
        x_bar = (1 + overrelax_rho) * x_new - overrelax_rho * x_prev
        X_bar = (1 + overrelax_rho) * X_new - overrelax_rho * X_prev

        return x_new, X_new, Y_new, x_bar, X_bar#, -1

    # -------------------------
    # 矩阵-向量接口（稀疏化）
    # -------------------------
    def A_matvec(self, x):
        flow = x.view(self.M, self.K)
        # 初始化结果 (N, K)
        div = torch.zeros((self.N, self.K), device=x.device, dtype=x.dtype)
        #index_add_采用原子加法，顺序随机，浮点数加法不满足严格结合律，每次产生的机器级舍入误差不同，导致每次运行结果略有不同，但整体趋势和收敛性不受影响
        div.index_add_(0, self.edges_dst, flow)
        div.index_add_(0, self.edges_src, -flow)
        return div.reshape(self.N * self.K)

    def AT_matvec(self, y):
        potentials = y.view(self.N, self.K)
        # tension: (M, K)
        tension = potentials[self.edges_dst] - potentials[self.edges_src]
        return tension.reshape(self.M * self.K)

    def S_matvec(self, X):
        K, N = self.K, self.N
        # pytorch的广播机制用于标量*向量时：
        # f_mat为N×K矩阵，此处操作应为对f_mat的每一列，用标量X_k去乘
        # 正确方法应为将X广播为1行K列，对应f_mat的K列，每一列一个标量与该列做乘法（列线性变换），即X_col = X.unsqueeze(0)
        # 或直接省略unsqueeze，运算符*会触发pytorch的自动标量乘广播
        # 此处X_col = X.unsqueeze(1)没有报错，是因为测试数据中N==K，掩盖了维度的不匹配
        blocks = self.f_mat * X  # N x K
        return blocks.reshape(N * K)

    def ST_matvec(self, Y):
        K, N = self.K, self.N
        Y_mat = Y.view(N, K)
        return torch.sum(self.f_mat * Y_mat, dim=0)#N,K -> K
    
    def K_matvec(self, x, X):
        """
        前向算子 K 作用于原始变量 (x, X)
        数学定义: K[x; X] = A(x) - S(X)
        返回: 维度为 (N * K,) 的张量 (与 Y 维度一致)
        """
        return self.A_matvec(x) - self.S_matvec(X)
    
    def KT_matvec(self, Y):
        """
        伴随算子 K^T 作用于对偶变量 Y
        数学定义: K^T Y = [A^T(Y); -S^T(Y)]
        返回: 一个元组 (KT_Y_x, KT_Y_X)，分别对应 x 和 X 的维度
              KT_Y_x: (M * K,)
              KT_Y_X: (K,)
        """
        return self.AT_matvec(Y), -self.ST_matvec(Y)

    def _setup_preconditioners(self):
        """
        根据 Pock-Chambolle 理论，计算对角预条件矩阵
        这使得预处理后的算子范数 ||K|| <= 1 严格成立，无需再做幂迭代估计。
        """
        N, K = self.N, self.K
        device = self.device
        
        # 1. 计算对偶变量 Y 的预条件 (Sigma)
        # Y 对应的约束矩阵行绝对值和 = 节点的度数 (in+out) + f_mat的绝对值
        # edges_src 和 edges_dst 记录了每条边的起点和终点
        node_degrees = torch.bincount(self.edges_src, minlength=N) + \
                       torch.bincount(self.edges_dst, minlength=N)
        
        # Sigma_inv shape: (N, K)
        Sigma_inv = node_degrees.unsqueeze(1).float() + torch.abs(self.f_mat)
        # 展平为 (N*K) 以匹配 Y
        self.Sigma = (1.0 / Sigma_inv).reshape(N * K).to(device)

        # 2. 计算原始变量 X 的预条件 (TX)
        # X 对应的约束矩阵列绝对值和 = f_mat的绝对值
        # TX_inv = torch.abs(self.f_mat)
        # # 防止除以 0 (有些节点不是commodity的起终点)
        # TX_inv = torch.clamp(TX_inv, min=1.0)
        self.TX = 0.5

        # 3. 计算原始变量 x 的预条件 (Tx)
        # x 对应的约束矩阵列绝对值和 = 2 (每条边一个+1起点，一个-1终点)
        # \mathcal(A) 是线性算子之一，不是图的关联矩阵A_inc或邻接矩阵A。它的每列有且仅有一个 +1 和一个 -1，所以列绝对值和恒为 2。
        # 因为所有边都是 2，我们可以直接使用标量 0.5 来加速计算，不占用显存
        self.Tx = 0.5

    # -------------------------
    # PDHG solver with automated tau/sigma tuning and relaxation theta
    # -------------------------
    def pdhg_solve(
        self,
        x0,
        X0,
        Y0,
        tau=None,
        sigma=None,
        max_iter=200000,
        tol=1e-5,
        verbose=True,
        overrelax_rho=1.0,
        check_interval=300,
        near_tol_check_interval=50,
        near_tol_check_factor=5.0,
        residual_mode="rel",
    ):
        if residual_mode not in {"abs", "rel"}:
            raise ValueError("residual_mode must be 'abs' or 'rel'")
        if check_interval <= 0:
            raise ValueError("check_interval must be positive")
        if near_tol_check_interval <= 0:
            raise ValueError("near_tol_check_interval must be positive")
        if near_tol_check_factor < 1.0:
            raise ValueError("near_tol_check_factor must be at least 1.0")

        device = self.device
        x = x0.to(device)
        X = X0.to(device)
        
        # ensure data on device
        self.p = self.p.to(device)
        self.c = self.c.to(device)
        self.d = self.d.to(device)
        self.W = self.W.to(device)
        self.f_mat = self.f_mat.to(device)
        
        self._setup_preconditioners()
        eta =torch.tensor(0.95, device=device)
        pweight = torch.tensor(1.0,device=device)
        tau = eta / pweight
        sigma = eta * pweight

        Y = Y0.to(device).clone()
        x_prev = x.clone()
        X_prev = X.clone()
        x_bar = x.clone()
        X_bar = X.clone()    

        best_residual=float('inf')
        last_restart_iter=0
        converged = False
        last_rp_val = float("nan")
        last_rd_val = float("nan")
        last_rp_rel_val = float("nan")
        last_rd_rel_val = float("nan")
        active_check_interval = int(check_interval)
        near_tol_interval = min(int(check_interval), int(near_tol_check_interval))
        near_tol_threshold = float(near_tol_check_factor) * float(tol)
        near_tol_checks_active = False
        next_check_iter = 0
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        

        for it in range(max_iter):
            x_new, X_new, Y_new, x_bar, X_bar = self.pdhg_step_fn(
                x_prev,
                X_prev,
                Y,
                x_bar,
                X_bar,
                sigma,
                tau,
                self.K,
                self.M,
                overrelax_rho
            )

            if it >= next_check_iter:
                # residuals
                with torch.no_grad():
                    # 1. 残差计算
                    A_x = self.A_matvec(x_new)
                    S_X = self.S_matvec(X_new)
                    S_d = self.S_matvec(self.d)
                    r_primal_vec = A_x - S_X
                    r_primal=torch.norm(r_primal_vec)
                    
                    dY=Y_new - Y
                    KTY_dx, KTY_dX = self.KT_matvec(dY)
                    dx=x_new - x_prev
                    dX=X_new - X_prev
                    r_dual_x_vec=(dx/tau)+KTY_dx
                    r_dual_X_vec=(dX/tau)+KTY_dX
                    r_dual_square=torch.sum(r_dual_x_vec**2)+torch.sum(r_dual_X_vec**2)
                    r_dual=torch.sqrt(r_dual_square)

                    one = torch.tensor(1.0, device=device, dtype=r_primal.dtype)
                    r_primal_den = torch.maximum(
                        torch.maximum(torch.maximum(one, torch.norm(A_x)), torch.norm(S_X)),
                        torch.norm(S_d),
                    )
                    r_primal_rel = r_primal / r_primal_den

                    KTY_norm = torch.sqrt(torch.sum(KTY_dx**2) + torch.sum(KTY_dX**2))
                    primal_tau_norm = torch.sqrt(
                        torch.sum((x_new / tau) ** 2) + torch.sum((X_new / tau) ** 2)
                    )
                    p_norm = torch.norm(self.p) * torch.sqrt(
                        torch.tensor(float(self.K), device=device, dtype=r_primal.dtype)
                    )
                    r_dual_den = torch.maximum(
                        torch.maximum(torch.maximum(one, primal_tau_norm), KTY_norm),
                        p_norm,
                    )
                    r_dual_rel = r_dual / r_dual_den
                    
                    rp_val = r_primal.item()
                    rd_val = r_dual.item()
                    rp_rel_val = r_primal_rel.item()
                    rd_rel_val = r_dual_rel.item()
                    last_rp_val = rp_val
                    last_rd_val = rd_val
                    last_rp_rel_val = rp_rel_val
                    last_rd_rel_val = rd_rel_val

                    if residual_mode == "rel":
                        r_primal_check = r_primal_rel
                        r_dual_check = r_dual_rel
                        rp_check_val = rp_rel_val
                        rd_check_val = rd_rel_val
                    else:
                        r_primal_check = r_primal
                        r_dual_check = r_dual
                        rp_check_val = rp_val
                        rd_check_val = rd_val

                    current_residual = max(rp_check_val, rd_check_val)
                    
                    #允许残差微小反弹，反弹过大则重置动量
                    if current_residual> best_residual*1.05:
                        last_restart_iter=it
                        # 重置外推点 (打断动量)
                        x_bar = x_new.clone()
                        X_bar = X_new.clone()
                        best_residual=current_residual
                        # 重置 primal-dual 平衡权重，有助于脱离当前死角
                        # pweight = torch.tensor(1.0, device=device)
                    else:
                        # 只有真正下降了才更新 best_residual
                        if current_residual<best_residual:
                            best_residual=current_residual
                    # 3. 更新 tau, sigma 和 pweight
                    tau, sigma, pweight = self.weight_update(
                        r_primal_check, r_dual_check, pweight, eta, tau, tol
                    )

                    if (
                        not near_tol_checks_active
                        and current_residual < near_tol_threshold
                        and near_tol_interval < active_check_interval
                    ):
                        near_tol_checks_active = True
                        active_check_interval = near_tol_interval
                    

                if verbose:
                    print(
                        f"Iter {it:6d} | r_p={r_primal:.2e} | r_d={r_dual:.2e} | "
                        f"r_p_rel={r_primal_rel:.2e} | r_d_rel={r_dual_rel:.2e} | "
                        f"mode={residual_mode} | pweight={pweight} | "
                        f"last_restart_iter={last_restart_iter}"
                    )

                if (rp_check_val < tol) and (rd_check_val < tol):
                    if residual_mode == "rel":
                        print(
                            f"Converged at iter {it}, r_p_rel={r_primal_rel:.2e}, "
                            f"r_d_rel={r_dual_rel:.2e}, r_p={r_primal:.2e}, "
                            f"r_d={r_dual:.2e}"
                        )
                    else:
                        print(
                            f"Converged at iter {it}, r_p={r_primal:.2e}, "
                            f"r_d={r_dual:.2e}, r_p_rel={r_primal_rel:.2e}, "
                            f"r_d_rel={r_dual_rel:.2e}"
                        )
                    converged = True
                    break

                next_check_iter = it + active_check_interval

            # 变量更新
            x_prev, X_prev = x_new, X_new
            Y = Y_new

        if not converged:
            print(
                f"Max iterations reached, r_p={last_rp_val:.2e}, "
                f"r_d={last_rd_val:.2e}, r_p_rel={last_rp_rel_val:.2e}, "
                f"r_d_rel={last_rd_rel_val:.2e}, last_restart_iter={last_restart_iter}"
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        if verbose:
            print(f"PDHG total time: {time.time() - t0:.4f} s")
        return x_new, X_new, Y_new

    def weight_update(self, r_primal, r_dual, pweight, eta, tau, tol):
        #接近收敛时保持当前权重，避免震荡
        ratio = r_primal / (r_dual + 1e-12)
        scaling = self.weight_update_scaling
        if r_primal < 3.0 * tol and r_dual < 3.0 * tol and 0.8<ratio<1.25:
            #return tau, eta * pweight, pweight
            #scaling:0.4->0.1，不锁死，仅限制调整幅度
            scaling=scaling*0.25
        
        log_p = torch.log(pweight)
        cond1 = ratio > 1.25
        cond2 = ratio < 0.8
        change = torch.where(
            cond1,
            scaling,
            torch.where(cond2, -scaling, torch.tensor(0.0, device=self.device)),
        )
        pweight_new = torch.exp(log_p + change)
        pweight_new = torch.clamp(pweight_new, 1e-5, 1e5)
        tau_new = eta / pweight_new
        sigma_new = eta * pweight_new
        return tau_new, sigma_new, pweight_new
    
    # prox functions
    def f1_prox(self, X_tilde, tau):
        return (X_tilde + 2.0 * tau * self.W * self.d) / (1.0 + 2.0 * tau * self.W)

    def proj(self, U, c):
        """
        Active Set 策略：只对违反容量约束的行进行 Sort 和精确投影。
        保持了数学的精确性（收敛快），同时避免了大量的无效计算（速度快）。
        """
        # 1. 基础处理：任何流量不能为负
        # U (M, K)
        U_clamped = torch.clamp(U, min=0.0)

        # 2. 计算每条边的总流量
        row_sum = U_clamped.sum(dim=1)

        # 3. 找出坏边（Active Constraints）：总流量超过容量 c 的边
        # c 是 (M,)
        mask = row_sum > c

        # --- 快速路径 ---
        # 如果没有任何边拥堵，直接返回
        if not mask.any():
            return U_clamped.reshape(self.M * self.K)

        # --- 慢速路径只针对坏边 ---
        # 提取坏边的容量和流量
        # c_active: (N_active, )
        # U_active: (N_active, K)
        c_active = c[mask]
        U_active = U_clamped[mask]

        # 只对 mask 选出来的这部分数据进行Sort
        # 这里的计算量从 M * K log K 降到了 N_active * K log K
        U_sorted, _ = torch.sort(U_active, dim=1, descending=True)

        # 单纯形投影逻辑

        # 计算前缀和 cumsum
        cssv = torch.cumsum(U_sorted, dim=1) - c_active.unsqueeze(1)

        # 生成对应的除数 range: [1, 2, 3, ..., K]
        # 注意：为了防止 shape 广播错误，一定要注意维度
        arange_k = torch.arange(1, self.K + 1, device=U.device, dtype=U.dtype)

        # 计算 rho 的候选值
        cond = U_sorted - cssv / arange_k > 0.0

        # 找到满足条件的最大索引 rho
        # cond 是 bool，转 float 算 sum 得到满足条件的个数，减 1 得到下标
        rho = cond.sum(dim=1, keepdim=True).long() - 1

        # 获取对应的 theta (阈值)
        # gather 用于从 active 的 cssv 中取对应 rho 位置的值
        theta = torch.gather(cssv, 1, rho) / (rho.float() + 1)

        # 执行投影：w = max(u - theta, 0)
        w_active = torch.clamp(U_active - theta, min=0.0)

        # 结果写回
        # 将计算好的拥堵边投影结果写回大矩阵
        # Clone 是为了不破坏原计算图的 Leaf（视具体 Autograd 需求，但在 PDHG 这种 volatile 上下文中通常是安全的）
        U_out = U_clamped.clone()
        U_out[mask] = w_active

        return U_out.reshape(self.M * self.K)

    def make_initials(
        self,
        warm_start=True,
        warm_start_batches="auto",
        warm_start_alpha="auto",
        warm_start_alpha_probe_steps=1,
        warm_start_final_scale="auto",
        warm_start_diagnostics=True,
    ):
        # 0. 基础全零初始化 (以防 W_adj 未准备好)
        if self.W_adj is None and warm_start:
            print("Warning: W_adj is None, falling back to cold start.")
            return self._generate_cold_start()

        # 1. 根据模式分发
        if warm_start:
            # return self._generate_warm_start()
            return self._generate_mwu_warm_start(
                batches=warm_start_batches,
                alpha=warm_start_alpha,
                alpha_probe_steps=warm_start_alpha_probe_steps,
                final_scale=warm_start_final_scale,
                diagnostics=warm_start_diagnostics,
            )
        else:
            return self._generate_cold_start()

    def _generate_cold_start(self):
        """
        Cold Start策略：
        对应原代码中 x0=None, X0=None 的情况。
        不运行 APSP，不进行路径追踪。
        x0 = 0
        X0 = 0
        Y0 = -kappa * (A(x0) - S(X0)) => 0
        """
        device = self.device
        dtype = self.dtype
        
        # 1. 初始化 x0 (全0)
        x0 = torch.zeros(self.M * self.K, device=device, dtype=dtype)
        
        # 2. 初始化 X0 (全0)
        X0 = torch.zeros(self.K, device=device, dtype=dtype)
        
        # 3. 初始化 Y0
        # 因为 x=0, X=0，所以 rY=0，进而 Y=0。
        # Y (N*K)
        Y0 = torch.zeros(self.N * self.K, device=device, dtype=dtype)

        return x0, X0, Y0

    def _load_ratio_stats(self, edge_loads, capacities):
        ratio = edge_loads.to(dtype=self.dtype) / (capacities + 1e-12)
        quantiles = torch.tensor(
            [0.5, 0.9, 0.95, 0.99, 1.0], device=self.device, dtype=self.dtype
        )
        q50, q90, q95, q99, qmax = torch.quantile(ratio, quantiles)
        return {
            "q50": q50.item(),
            "q90": q90.item(),
            "q95": q95.item(),
            "q99": q99.item(),
            "max": qmax.item(),
            "over_1": int((ratio > 1.0).sum().item()),
            "over_2": int((ratio > 2.0).sum().item()),
            "over_5": int((ratio > 5.0).sum().item()),
        }

    def _warm_start_primal_residual(self, x_flat, X):
        with torch.no_grad():
            A_x = self.A_matvec(x_flat)
            S_X = self.S_matvec(X)
            S_d = self.S_matvec(self.d)
            r_primal = torch.norm(A_x - S_X)
            one = torch.tensor(1.0, device=self.device, dtype=self.dtype)
            denom = torch.maximum(
                torch.maximum(torch.maximum(one, torch.norm(A_x)), torch.norm(S_X)),
                torch.norm(S_d),
            )
            return r_primal.item(), (r_primal / denom).item()

    def _estimate_flow_weighted_alpha(
        self, x_matrix, y_matrix, chunk_edges=64, alpha_min=0.01, alpha_max=1.0
    ):
        """Estimate alpha from flow-weighted reduced-cost consistency.

        For Y[u, k] = dist(u, dst_k), path edges should satisfy
        p_e + alpha * (Y[dst_e, k] - Y[src_e, k]) ~= 0, equivalently
        alpha * (Y[src_e, k] - Y[dst_e, k]) ~= p_e.
        """
        total_flow = torch.sum(x_matrix)
        if total_flow <= 0:
            return 0.0, 0.0, 0.0

        numerator = torch.zeros((), device=self.device, dtype=self.dtype)
        denominator = torch.zeros((), device=self.device, dtype=self.dtype)
        valid_flow = torch.zeros((), device=self.device, dtype=self.dtype)
        eps = torch.tensor(1e-12, device=self.device, dtype=self.dtype)

        for start in range(0, self.M, chunk_edges):
            end = min(start + chunk_edges, self.M)
            flow = x_matrix[start:end]
            src = self.edges_src[start:end]
            dst = self.edges_dst[start:end]
            delta = y_matrix[src] - y_matrix[dst]
            valid = (flow > 0.0) & (delta > eps)
            if not valid.any():
                continue

            valid_flow_chunk = torch.where(valid, flow, torch.zeros_like(flow))
            numerator = numerator + torch.sum(
                valid_flow_chunk * self.p[start:end].unsqueeze(1)
            )
            denominator = denominator + torch.sum(valid_flow_chunk * delta)
            valid_flow = valid_flow + torch.sum(valid_flow_chunk)

        if denominator <= 0:
            return 0.0, 0.0, (valid_flow / total_flow).item()

        alpha_raw = (numerator / denominator).item()
        alpha_clipped = min(max(alpha_raw, alpha_min), alpha_max)
        valid_share = (valid_flow / total_flow).item()
        return alpha_clipped, alpha_raw, valid_share

    def _alpha_candidates(self, alpha0, alpha_max=1.0):
        values = [0.0]
        if alpha0 > 0.0:
            values.extend([alpha0 / 3.0, alpha0, min(alpha0 * 3.0, alpha_max)])
        values.append(alpha_max)

        result = []
        seen = set()
        for value in values:
            clipped = min(max(float(value), 0.0), alpha_max)
            key = round(clipped, 12)
            if key in seen:
                continue
            seen.add(key)
            result.append(clipped)
        return result

    def _probe_alpha_candidate(self, x0, X0, Y0, probe_steps, tol=1e-5):
        self._setup_preconditioners()
        eta = torch.tensor(0.95, device=self.device)
        pweight = torch.tensor(1.0, device=self.device)
        tau = eta / pweight
        sigma = eta * pweight

        x_prev = x0.clone()
        X_prev = X0.clone()
        Y = Y0.clone()
        x_bar = x_prev.clone()
        X_bar = X_prev.clone()

        rp_rel_val = float("inf")
        rd_rel_val = float("inf")
        rp_val = float("inf")
        rd_val = float("inf")

        with torch.no_grad():
            for _ in range(max(1, probe_steps)):
                x_new, X_new, Y_new, x_bar, X_bar = self.pdhg_step_fn(
                    x_prev,
                    X_prev,
                    Y,
                    x_bar,
                    X_bar,
                    sigma,
                    tau,
                    self.K,
                    self.M,
                    1.0,
                )

                A_x = self.A_matvec(x_new)
                S_X = self.S_matvec(X_new)
                S_d = self.S_matvec(self.d)
                r_primal = torch.norm(A_x - S_X)

                dY = Y_new - Y
                KTY_dx, KTY_dX = self.KT_matvec(dY)
                dx = x_new - x_prev
                dX = X_new - X_prev
                r_dual_x_vec = (dx / tau) + KTY_dx
                r_dual_X_vec = (dX / tau) + KTY_dX
                r_dual = torch.sqrt(
                    torch.sum(r_dual_x_vec**2) + torch.sum(r_dual_X_vec**2)
                )

                one = torch.tensor(1.0, device=self.device, dtype=self.dtype)
                r_primal_den = torch.maximum(
                    torch.maximum(torch.maximum(one, torch.norm(A_x)), torch.norm(S_X)),
                    torch.norm(S_d),
                )
                r_primal_rel = r_primal / r_primal_den

                KTY_norm = torch.sqrt(torch.sum(KTY_dx**2) + torch.sum(KTY_dX**2))
                primal_tau_norm = torch.sqrt(
                    torch.sum((x_new / tau) ** 2) + torch.sum((X_new / tau) ** 2)
                )
                p_norm = torch.norm(self.p) * torch.sqrt(
                    torch.tensor(float(self.K), device=self.device, dtype=self.dtype)
                )
                r_dual_den = torch.maximum(
                    torch.maximum(torch.maximum(one, primal_tau_norm), KTY_norm),
                    p_norm,
                )
                r_dual_rel = r_dual / r_dual_den

                tau, sigma, pweight = self.weight_update(
                    r_primal_rel, r_dual_rel, pweight, eta, tau, tol
                )

                x_prev, X_prev, Y = x_new, X_new, Y_new
                rp_val = r_primal.item()
                rd_val = r_dual.item()
                rp_rel_val = r_primal_rel.item()
                rd_rel_val = r_dual_rel.item()

        imbalance = abs(math.log((rp_rel_val + 1e-30) / (rd_rel_val + 1e-30)))
        score = max(rp_rel_val, rd_rel_val) * (1.0 + 0.05 * imbalance)

        del x_prev, X_prev, Y, x_bar, X_bar
        if "x_new" in locals():
            del x_new, X_new, Y_new
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return {
            "r_p": rp_val,
            "r_d": rd_val,
            "r_p_rel": rp_rel_val,
            "r_d_rel": rd_rel_val,
            "score": score,
        }

    def _select_warm_start_alpha(
        self, x_flat, X0, y_matrix, alpha0, probe_steps, diagnostics
    ):
        candidates = self._alpha_candidates(alpha0)
        if probe_steps <= 0:
            return alpha0, []

        probe_results = []
        best_alpha = candidates[0]
        best_score = float("inf")

        for candidate in candidates:
            Y0 = y_matrix.reshape(-1) * torch.tensor(
                candidate, device=self.device, dtype=self.dtype
            )
            metrics = self._probe_alpha_candidate(x_flat, X0, Y0, probe_steps)
            metrics["alpha"] = candidate
            probe_results.append(metrics)
            if metrics["score"] < best_score:
                best_score = metrics["score"]
                best_alpha = candidate
            del Y0
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        if diagnostics:
            print("warm_start alpha_probe:")
            for row in probe_results:
                print(
                    "  alpha={alpha:.6g} | score={score:.3e} | "
                    "r_p_rel={r_p_rel:.3e} | r_d_rel={r_d_rel:.3e}".format(**row)
                )
            print(f"warm_start alpha_selected={best_alpha:.6g}")

        return best_alpha, probe_results

    def _parse_warm_start_batches(self, batches):
        if batches is None:
            return "auto", None
        if isinstance(batches, str):
            normalized = batches.strip().lower()
            if normalized == "auto":
                return "auto", None
            try:
                batches = int(normalized)
            except ValueError as exc:
                raise ValueError(
                    "warm-start batches must be 'auto' or a positive integer"
                ) from exc
        if isinstance(batches, bool) or int(batches) != batches:
            raise ValueError("warm-start batches must be 'auto' or a positive integer")
        batches = int(batches)
        if batches <= 0:
            raise ValueError("warm-start batches must be positive")
        return "manual", batches

    def _select_warm_start_batches_from_diagnostics(
        self,
        diagnostic_loads,
        target_first_batch_ratio=1.2,
        min_batches=1,
        max_batches=50,
    ):
        if target_first_batch_ratio <= 0.0:
            raise ValueError("target_first_batch_ratio must be positive")
        if min_batches <= 0 or max_batches < min_batches:
            raise ValueError("invalid adaptive warm-start batch bounds")

        stats = self._load_ratio_stats(diagnostic_loads, self.c)
        estimated = int(math.ceil(stats["max"] / target_first_batch_ratio))
        estimated = max(min_batches, estimated)
        selected = min(estimated, max_batches)
        return selected, {
            "target_first_batch_ratio": float(target_first_batch_ratio),
            "estimated": estimated,
            "selected": selected,
            "max_batches": int(max_batches),
            "cap_hit": estimated > max_batches,
            "stats": stats,
        }

    def _select_warm_start_final_scale(
        self,
        edge_loads,
        final_scale="auto",
        target_max_ratio=1.0,
        max_scale=0.9,
    ):
        if target_max_ratio <= 0.0:
            raise ValueError("target_max_ratio must be positive")
        if isinstance(final_scale, str):
            normalized = final_scale.strip().lower()
            if normalized != "auto":
                try:
                    final_scale = float(normalized)
                except ValueError as exc:
                    raise ValueError(
                        "warm-start final scale must be 'auto' or a positive float"
                    ) from exc
            else:
                ratio = edge_loads.to(dtype=self.dtype) / (self.c + 1e-12)
                max_ratio = torch.max(ratio).item()
                raw_scale = target_max_ratio / max(max_ratio, target_max_ratio)
                selected = min(raw_scale, max_scale)
                return selected, {
                    "mode": "auto",
                    "basis": "max",
                    "basis_value": max_ratio,
                    "raw": raw_scale,
                    "selected": selected,
                    "target_max_ratio": float(target_max_ratio),
                    "max_scale": float(max_scale),
                    "cap_hit": raw_scale > max_scale,
                }

        final_scale = float(final_scale)
        if final_scale <= 0.0:
            raise ValueError("warm-start final scale must be positive")
        return final_scale, {
            "mode": "manual",
            "basis": "manual",
            "basis_value": float("nan"),
            "raw": final_scale,
            "selected": final_scale,
            "target_max_ratio": float(target_max_ratio),
            "max_scale": float(max_scale),
            "cap_hit": False,
        }

    def _update_capped_shifted_barrier_weights(
        self,
        edge_loads,
        capacities,
        base_cost,
        out_weights,
        penalty_buffer,
        denominator_buffer,
        rho=0.88,
        lam=1.0,
        eps=0.05,
        penalty_cap=20.0,
    ):
        """Update edge weights with a capacity-avoidance barrier.

        penalty = 1 + lam * relu((r - rho) / max(1 - r, eps))^2,
        capped by penalty_cap, where r = load / capacity.
        """
        penalty_buffer.copy_(edge_loads)
        penalty_buffer.div_(capacities)

        denominator_buffer.copy_(penalty_buffer)
        denominator_buffer.neg_().add_(1.0)
        denominator_buffer.clamp_(min=eps)

        penalty_buffer.sub_(rho).clamp_(min=0.0)
        penalty_buffer.div_(denominator_buffer)
        penalty_buffer.mul_(penalty_buffer)
        penalty_buffer.mul_(lam).add_(1.0)
        penalty_buffer.clamp_(max=penalty_cap)

        torch.mul(base_cost, penalty_buffer, out=out_weights)

    def _route_shortest_path_batch(
        self,
        P,
        edge_lookup,
        batch_demands,
        x_total=None,
        edge_loads=None,
    ):
        curr_nodes = self.k_dst.clone()
        active_mask = torch.ones(self.K, dtype=torch.bool, device=self.device)

        if edge_loads is None:
            edge_loads = torch.zeros(self.M, dtype=self.dtype, device=self.device)

        for _ in range(self.N):
            reached_src = curr_nodes == self.k_src
            active_mask.masked_fill_(reached_src, False)

            if not active_mask.any():
                break

            prev_nodes = P[self.k_src, curr_nodes]
            edge_ids = edge_lookup[prev_nodes, curr_nodes]
            valid_step = active_mask & (edge_ids >= 0) & (prev_nodes >= 0)

            if not valid_step.any():
                break

            valid_k_indices = torch.nonzero(valid_step, as_tuple=True)[0]
            valid_e_indices = edge_ids[valid_step]
            flow_values = batch_demands[valid_step]

            if x_total is not None:
                x_total.index_put_(
                    (valid_e_indices, valid_k_indices), flow_values, accumulate=True
                )
            if flow_values.dtype == edge_loads.dtype:
                edge_load_values = flow_values
            else:
                edge_load_values = flow_values.to(dtype=edge_loads.dtype)
            edge_loads.index_put_(
                (valid_e_indices,), edge_load_values, accumulate=True
            )
            curr_nodes[valid_step] = prev_nodes[valid_step]

        return edge_loads

    def _print_warm_start_diagnostics(
        self,
        batches,
        batch_mode,
        batch_selection_info,
        aon_loads,
        first_batch_loads,
        final_loads,
        x_final,
        X_final,
        alpha_mode,
        alpha_raw,
        alpha_flow,
        alpha_selected,
        alpha_valid_share,
        probe_steps,
        final_scale_info,
    ):
        print("warm_start diagnostics:")
        print(f"  batches={batches} (mode={batch_mode})")
        if batch_selection_info is not None:
            batch_stats = batch_selection_info["stats"]
            print(
                "  auto_batch: "
                f"target_first_max={batch_selection_info['target_first_batch_ratio']:.3g}, "
                f"estimated={batch_selection_info['estimated']}, "
                f"selected={batch_selection_info['selected']}, "
                f"max_cap={batch_selection_info['max_batches']}, "
                f"cap_hit={batch_selection_info['cap_hit']}"
            )
            print(
                "  aon_load/cap: "
                f"p50={batch_stats['q50']:.3g}, p90={batch_stats['q90']:.3g}, "
                f"p99={batch_stats['q99']:.3g}, max={batch_stats['max']:.3g}, "
                f"over1={batch_stats['over_1']}/{self.M}, over2={batch_stats['over_2']}"
            )
        elif aon_loads is not None:
            aon_stats = self._load_ratio_stats(aon_loads, self.c)
            print(
                "  aon_load/cap: "
                f"p50={aon_stats['q50']:.3g}, p90={aon_stats['q90']:.3g}, "
                f"p99={aon_stats['q99']:.3g}, max={aon_stats['max']:.3g}, "
                f"over1={aon_stats['over_1']}/{self.M}, over2={aon_stats['over_2']}"
            )
        if first_batch_loads is not None:
            first_stats = self._load_ratio_stats(first_batch_loads, self.c)
            print(
                "  first_batch_load/cap: "
                f"p50={first_stats['q50']:.3g}, p90={first_stats['q90']:.3g}, "
                f"p99={first_stats['q99']:.3g}, max={first_stats['max']:.3g}, "
                f"over1={first_stats['over_1']}/{self.M}, over2={first_stats['over_2']}"
            )

        raw_stats = self._load_ratio_stats(final_loads, self.c)
        final_scale = final_scale_info["selected"]
        scaled_stats = self._load_ratio_stats(final_loads * final_scale, self.c)
        print(
            "  final_load/cap before_scale: "
            f"p50={raw_stats['q50']:.3g}, p90={raw_stats['q90']:.3g}, "
            f"p99={raw_stats['q99']:.3g}, max={raw_stats['max']:.3g}, "
            f"over1={raw_stats['over_1']}/{self.M}, over2={raw_stats['over_2']}"
        )
        print(
            "  final_load/cap after_scale: "
            f"p50={scaled_stats['q50']:.3g}, p90={scaled_stats['q90']:.3g}, "
            f"p99={scaled_stats['q99']:.3g}, max={scaled_stats['max']:.3g}, "
            f"over1={scaled_stats['over_1']}/{self.M}, over2={scaled_stats['over_2']}"
        )
        print(
            "  final_scale: "
            f"mode={final_scale_info['mode']}, selected={final_scale:.6g}, "
            f"raw={final_scale_info['raw']:.6g}, "
            f"basis={final_scale_info['basis']}, "
            f"basis_value={final_scale_info['basis_value']:.6g}, "
            f"target_max={final_scale_info['target_max_ratio']:.3g}, "
            f"max={final_scale_info['max_scale']:.3g}, "
            f"cap_hit={final_scale_info['cap_hit']}"
        )

        r_p, r_p_rel = self._warm_start_primal_residual(x_final.reshape(-1), X_final)
        print(f"  initial_primal_residual: r_p={r_p:.3e}, r_p_rel={r_p_rel:.3e}")
        print(
            "  alpha: "
            f"mode={alpha_mode}, flow_raw={alpha_raw:.6g}, "
            f"flow_clipped={alpha_flow:.6g}, selected={alpha_selected:.6g}, "
            f"valid_flow_share={alpha_valid_share:.3g}, probe_steps={probe_steps}"
        )

    def _generate_mwu_warm_start(
        self,
        batches="auto",
        alpha="auto",
        alpha_probe_steps=1,
        final_scale="auto",
        diagnostics=True,
    ):
        if alpha_probe_steps < 0:
            raise ValueError("warm-start alpha probe steps must be non-negative")

        device = self.device
        dtype = self.dtype
        K, M, N = self.K, self.M, self.N
        batch_mode, resolved_batches = self._parse_warm_start_batches(batches)
        
        k_src, k_dst = self.k_src, self.k_dst
        demands, capacities = self.d, self.c
        base_cost = self.p 
        
        # [优化1] 预分配结果容器
        x_total = torch.zeros((M, K), dtype=dtype, device=device)
        
        # [优化2] 缓存边的负载 (M,)，避免每轮对 (M, K) 做 sum(dim=1)
        # 和 cost/capacity 保持同 dtype，避免每轮 barrier 更新时重复 cast。
        current_edge_loads = torch.zeros(M, dtype=dtype, device=device)
        current_edge_weights = base_cost.clone()
        penalty_buffer = torch.empty_like(base_cost)
        penalty_denominator = torch.empty_like(base_cost)

        # Edge lookup: (N, N) -> edge_index
        edge_lookup = torch.full((N, N), -1, dtype=torch.long, device=device)
        edge_lookup[self.edges_src, self.edges_dst] = torch.arange(M, device=device)

        # 预分配 Buffer，避免循环内重复 malloc
        adj_matrix = torch.full((N, N), float('inf'), dtype=dtype, device=device)
        # adj_matrix.fill_diagonal_(0.0) # 放到循环里一起做

        last_D = None
        if self.W_adj is not None:
            del self.W_adj
            self.W_adj = None

        first_D = None
        first_P = None
        base_D = None
        aon_edge_loads = None
        batch_selection_info = None

        if batch_mode == "auto":
            adj_matrix.fill_(float('inf'))
            adj_matrix.diagonal().fill_(0.0)
            adj_matrix[self.edges_src, self.edges_dst] = base_cost
            first_D, first_P, _ = ws.parallel_bellman_ford_gpu(
                adj_matrix, device=device, dtype=dtype
            )
            base_D = first_D
            aon_edge_loads = self._route_shortest_path_batch(
                first_P, edge_lookup, demands
            )
            resolved_batches, batch_selection_info = (
                self._select_warm_start_batches_from_diagnostics(aon_edge_loads)
            )

        batches = resolved_batches
        chunk_demands = demands / batches

        first_batch_edge_loads = None

        for b in range(batches):
            # --- A. 重建邻接矩阵 ---
            # 直接赋值，比 fill + fill_diagonal 略快，利用广播
            if b == 0 and first_P is not None:
                D, P = first_D, first_P
            else:
                adj_matrix.fill_(float('inf'))
                adj_matrix.diagonal().fill_(0.0)
                adj_matrix[self.edges_src, self.edges_dst] = current_edge_weights

                # --- B. 运行 APSP ---
                # 假设返回 (Distance, Predecessors, _)
                # P[src, dst] = predecessor of dst on path from src
                D, P, _ = ws.parallel_bellman_ford_gpu(
                    adj_matrix, device=device, dtype=dtype
                )
                if b == 0:
                    base_D = D
            last_D = D

            # --- C. 路径追踪 (反向回溯: DST -> SRC) ---
            self._route_shortest_path_batch(
                P, edge_lookup, chunk_demands, x_total, current_edge_loads
            )

            if b == 0:
                first_batch_edge_loads = current_edge_loads.clone()

            # --- D. 拥塞感知更新 (MWU) ---
            if b < batches - 1:
                self._update_capped_shifted_barrier_weights(
                    current_edge_loads,
                    capacities,
                    base_cost,
                    current_edge_weights,
                    penalty_buffer,
                    penalty_denominator,
                )

        # --- E. 结果组装 ---
        final_edge_loads = current_edge_loads.clone()
        final_scale_selected, final_scale_info = self._select_warm_start_final_scale(
            final_edge_loads, final_scale=final_scale
        )
        x_final = x_total.mul_(final_scale_selected) # In-place mul
        X_final = demands * final_scale_selected

        # --- F. Dual 初始化 ---
        # Dual 使用 base-cost shortest path potential，和原始 PDHG cost 对齐。
        if base_D is None:
            adj_matrix.fill_(float('inf'))
            adj_matrix.diagonal().fill_(0.0)
            adj_matrix[self.edges_src, self.edges_dst] = base_cost
            base_D, _, _ = ws.parallel_bellman_ford_gpu(
                adj_matrix, device=device, dtype=dtype
            )

        # 确保 last_D 存在
        if last_D is None:
            # Fallback for batches=0 case
            last_D = base_D

        # Y[u, k] ~ dist(u, k_dst)
        # base_D: (N, N), k_dst: (K,)
        # result: (N, K)

        # 跟随primal惩罚建立节点势能的Y_matrix
        # Y_matrix = last_D[:, k_dst]
        # 采用首次APSP初始化的节点势能的Y_matrix，避免后续批次的惩罚影响
        Y_matrix = base_D[:, k_dst]

        # 处理 Inf
        finite_mask = torch.isfinite(Y_matrix)
        if finite_mask.any():
            max_val = Y_matrix[finite_mask].max()
            # 使用 where 填充
            Y_matrix = torch.where(finite_mask, Y_matrix, max_val * 2.0)
        else:
            Y_matrix.zero_()

        if alpha == "auto":
            alpha_flow, alpha_raw, alpha_valid_share = self._estimate_flow_weighted_alpha(
                x_final, Y_matrix
            )
            alpha_selected, _ = self._select_warm_start_alpha(
                x_final.reshape(-1),
                X_final,
                Y_matrix,
                alpha_flow,
                alpha_probe_steps,
                diagnostics,
            )
            alpha_mode = "auto"
        else:
            alpha_selected = float(alpha)
            alpha_flow = alpha_selected
            alpha_raw = alpha_selected
            alpha_valid_share = 1.0
            alpha_mode = "manual"

        if diagnostics:
            self._print_warm_start_diagnostics(
                batches,
                batch_mode,
                batch_selection_info,
                aon_edge_loads,
                first_batch_edge_loads,
                final_edge_loads,
                x_final,
                X_final,
                alpha_mode,
                alpha_raw,
                alpha_flow,
                alpha_selected,
                alpha_valid_share,
                alpha_probe_steps,
                final_scale_info,
            )

        alpha_tensor = torch.tensor(alpha_selected, device=device, dtype=dtype)
        return x_final.reshape(-1), X_final, Y_matrix.reshape(-1) * alpha_tensor

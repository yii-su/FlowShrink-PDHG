import sys
import site
import os
import numpy as np
import scipy.sparse as sp
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from FlowShrink import utils
from FlowShrink import sndlib_topology

class MPAXSolver:
    def __init__(self, dtype=np.float64):
        self.dtype = dtype
        
    def create_data(self, num_nodes, k_neighbors, num_commodities, seed=1, scale=300.0):
        self.N = num_nodes
        self.K = num_commodities

        # adjacency and incidence
        W_adj = utils.create_base_network(self.N, k_neighbors, seed)
        self.W_adj = utils.ensure_weak_connectivity(W_adj, seed)
        self.A_inc, self.p = utils.adjacency_to_incidence(W_adj)  # (N, M)
        self.A_inc = self.A_inc.astype(self.dtype)
        self.p = self.p.astype(self.dtype)
        commodities = utils.create_commodities(W_adj, self.K, 10.0, seed)

        # capacities
        self.c = utils.generate_capacity_constraints(
            self.A_inc, commodities, 1.0, 5.0, seed=seed
        ).astype(self.dtype)

        # argmin 找到每列最小值的索引（即 -1 所在的行索引）
        self.edges_src = np.argmin(self.A_inc, axis=0)
        # argmax 找到每列最大值的索引（即 1 所在的行索引）
        self.edges_dst = np.argmax(self.A_inc, axis=0)
        self.M = self.A_inc.shape[1]
        #del self.A_inc

        # W, d
        # self.W已经乘了W_scale
        self.W = (
            utils.generate_weight(self.K, dimtype="vector", seed=seed) * float(scale)
        ).astype(self.dtype)
        commodity_src = np.array([c[0] for c in commodities])
        commodity_dst = np.array([c[1] for c in commodities])
        demands = np.array([c[2] for c in commodities], dtype=self.dtype)
        self.d = demands
        self.k_src = commodity_src
        self.k_dst = commodity_dst

        # f_mat (N,K) small-ish dense (-1,0,1)
        self.f_list = []
        for kk in range(self.K):
            f_np = np.zeros((self.N,1), dtype=self.dtype)
            s_idx, t_idx = commodities[kk][0], commodities[kk][1]
            f_np[s_idx] = -1.0
            f_np[t_idx] = 1.0
            self.f_list.append(f_np)
        del commodities

        return self.A_inc, self.c, self.d, self.f_list, self.p, self.W

    def create_data_from_sndlib(
        self,
        path,
        num_commodities=None,
        seed=1,
        scale=300.0,
        max_demand=10.0,
        capacity_factor_min=1.0,
        capacity_factor_max=5.0,
        capacity_strategy="uniform",
    ):
        """Create an MCNF instance from an SNDlib native topology file."""
        instance = sndlib_topology.create_sndlib_mcnf_instance(
            path=path,
            num_commodities=num_commodities,
            seed=seed,
            max_demand=max_demand,
            capacity_factor_min=capacity_factor_min,
            capacity_factor_max=capacity_factor_max,
            capacity_strategy=capacity_strategy,
        )
        return self.create_data_from_arrays(
            adjacency=instance["adjacency"],
            edge_src=instance["edge_src"],
            edge_dst=instance["edge_dst"],
            edge_cost=instance["edge_cost"],
            edge_capacity=instance["edge_capacity"],
            commodity_src=instance["commodity_src"],
            commodity_dst=instance["commodity_dst"],
            commodity_demand=instance["commodity_demand"],
            commodity_weight=instance["commodity_weight"],
            scale=scale,
        )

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

        The input schema matches the converted .npz files produced by
        scripts/convert_siouxfalls.py. Node indices must be zero-based.
        """
        adjacency = np.asarray(adjacency, dtype=self.dtype)
        edge_src = np.asarray(edge_src, dtype=np.int64)
        edge_dst = np.asarray(edge_dst, dtype=np.int64)
        edge_cost = np.asarray(edge_cost, dtype=self.dtype)
        edge_capacity = np.asarray(edge_capacity, dtype=self.dtype)
        commodity_src = np.asarray(commodity_src, dtype=np.int64)
        commodity_dst = np.asarray(commodity_dst, dtype=np.int64)
        commodity_demand = np.asarray(commodity_demand, dtype=self.dtype)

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
                commodity_weight = np.asarray(commodity_weight, dtype=self.dtype)[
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
            commodity_weight = np.ones(K, dtype=self.dtype)
        else:
            commodity_weight = np.asarray(commodity_weight, dtype=self.dtype)
            if commodity_weight.shape[0] != K:
                raise ValueError("commodity_weight must match commodity count")
        if np.any(commodity_weight <= 0.0):
            raise ValueError("commodity weights must be positive")
        commodity_weight = commodity_weight * float(scale)

        self.K = int(K)
        self.M = int(M)
        self.W_adj = adjacency
        self.edges_src = edge_src
        self.edges_dst = edge_dst
        self.p = edge_cost
        self.c = edge_capacity
        self.W = commodity_weight.astype(self.dtype)
        self.d = commodity_demand.astype(self.dtype)
        self.k_src = commodity_src
        self.k_dst = commodity_dst

        self.A_inc = np.zeros((self.N, self.M), dtype=self.dtype)
        edge_idx = np.arange(self.M)
        self.A_inc[edge_src, edge_idx] = -1.0
        self.A_inc[edge_dst, edge_idx] = 1.0

        self.f_list = []
        for kk in range(self.K):
            f_np = np.zeros((self.N, 1), dtype=self.dtype)
            f_np[commodity_src[kk]] = -1.0
            f_np[commodity_dst[kk]] = 1.0
            self.f_list.append(f_np)

        return self.A_inc, self.c, self.d, self.f_list, self.p, self.W

    def create_data_from_npz(
        self,
        path,
        scale=300.0,
        demand_scale=1.0,
        max_commodities=None,
    ):
        """Load a converted real-world MCNF dataset saved as .npz."""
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
    
    def solve_mcnf_with_mpax(self,A_inc, c_cap, d, f_list, p, W_vec):
        import jax
        from mpax import create_qp, raPDHG

        jax.config.update("jax_enable_x64", True)
        """
        使用 MPAX 求解多商品网络流 QP 问题
        
        参数:
        A_inc: 节点-边关联矩阵 (N, M)
        c_cap: 边的容量上限向量 (M,)
        d: 需求量向量 (K,)
        f_list: 包含每个商品 source-destination 列向量的列表, 每个 shape=(N, 1)
        p: 边上的单位运输成本向量 (M,)
        W_vec: 权重的对角线向量 (K,)
        """
        # 维度信息
        N, M = A_inc.shape
        K = len(d)
        
        # 变量总长度 y = [x; X]
        num_x = M * K
        num_X = K
        num_vars = num_x + num_X
        
        # ==========================================
        # 1. 目标函数: Q, c_obj
        # ==========================================
        # 构建 Q = diag([0, ..., 0, 2w_1, ..., 2w_K])
        Q_X = sp.diags(2 * W_vec, format='csc')
        Q = sp.block_diag((sp.csc_matrix((num_x, num_x)), Q_X), format='csc')
        
        # 构建 c_obj = [p_tilde; -2Wd]
        p_tilde = np.tile(p, K)  # 将 p 重复 K 次
        c_obj_X = -2 * W_vec * d
        c_obj = np.concatenate([p_tilde, c_obj_X])
        
        # ==========================================
        # 2. 等式约束: A_eq * y = b_eq
        # ==========================================
        # \mathcal{A} = I_K \otimes A_inc
        A_cal = sp.kron(sp.eye(K), A_inc, format='csc')
        
        # S 矩阵: 以 f_k 为对角块的块对角矩阵
        S_blocks = [sp.csc_matrix(f) for f in f_list]
        S = sp.block_diag(S_blocks, format='csc')
        
        # A_eq = [A_cal, -S]
        A_eq = sp.hstack([A_cal, -S], format='csc')
        b_eq = np.zeros(N * K)
        
        # ==========================================
        # 3. 不等式约束: G * y >= h
        # ==========================================
        # \mathcal{C} = [I_m, I_m, ..., I_m] (水平拼接 K 个 I_m)
        C_cal = sp.hstack([sp.eye(M, format='csc') for _ in range(K)], format='csc')
        
        # G = [-\mathcal{C}, 0]
        G = sp.hstack([-C_cal, sp.csc_matrix((M, num_X))], format='csc')
        h = -c_cap
        
        # ==========================================
        # 4. 边界约束: l <= y <= u
        # ==========================================
        l = np.zeros(num_vars)
        u_x = np.full(num_x, np.inf)
        u = np.concatenate([u_x, d])  # 流量 x 无上界, 交付量 X 的上界为需求 d
        
        # ==========================================
        # 5. 调用 MPAX 求解
        # ==========================================
        qp = create_qp(Q, c_obj, A_eq, b_eq, G, h, l, u, use_sparse_matrix=True)
        
        print("MPAX QP 建立完成，开始求解...")
        solver = raPDHG(eps_abs=1e-2, eps_rel=1e-4, verbose=True,jit=True)
        result = solver.optimize(qp)
        
        # 提取解
        y_opt = result.primal_solution
        x_opt = y_opt[:num_x]
        X_opt = y_opt[num_x:]
        
        return x_opt, X_opt

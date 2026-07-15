import sys
import site
import os
import jax
import numpy as np
import scipy.sparse as sp
from mpax import create_qp, raPDHG
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from FlowShrink import utils

class MPAXSolver:
    def __init__(self, dtype=np.float64):
        self.dtype = dtype
        
    def create_data(self, num_nodes, k_neighbors, num_commodities, seed=1):
        self.N = num_nodes
        self.K = num_commodities

        # adjacency and incidence
        W_adj = utils.create_base_network(self.N, k_neighbors, seed)
        self.W_adj = utils.ensure_weak_connectivity(W_adj, seed)
        self.A_inc, self.p = utils.adjacency_to_incidence(W_adj)  # (N, M)
        commodities = utils.create_commodities(W_adj, self.K, 10.0, seed)

        # capacities
        self.c = utils.generate_capacity_constraints(
            self.A_inc, commodities, 1.0, 5.0, seed=seed
        )

        # argmin 找到每列最小值的索引（即 -1 所在的行索引）
        self.edges_src = np.argmin(self.A_inc, axis=0)
        # argmax 找到每列最大值的索引（即 1 所在的行索引）
        self.edges_dst = np.argmax(self.A_inc, axis=0)
        self.M = self.A_inc.shape[1]
        #del self.A_inc

        # W, d
        W_scale = 300.0
        # self.W已经乘了W_scale
        self.W = utils.generate_weight(self.K, dimtype="vector", seed=seed) * W_scale
        commodity_src = np.array([c[0] for c in commodities])
        commodity_dst = np.array([c[1] for c in commodities])
        demands = np.array([c[2] for c in commodities])
        self.d = demands
        self.k_src = commodity_src
        self.k_dst = commodity_dst
        del W_scale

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
    
    def solve_mcnf_with_mpax(self,A_inc, c_cap, d, f_list, p, W_vec):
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
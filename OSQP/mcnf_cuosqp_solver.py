import sys
import torch
import numpy as np
import scipy.sparse as sp
import osqp
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from FlowShrink import utils
from FlowShrink import shortest_paths_gpu as ws

# 强制指定使用的 GPU 编号为 'cuda:0'
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

class OSQPSolver:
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
        commodity_src = [c[0] for c in commodities]
        commodity_dst = [c[1] for c in commodities]
        demands = [c[2] for c in commodities]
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
    
    def solve_mcnf_osqp(self,A_dense, c, d, S_blocks, p, W_diag):
        """
        参数:
        A_dense: 网络关联矩阵 (n, m)
        c: 边容量向量 (m,)
        d: 需求向量 (K,)
        S_blocks: 列表，包含 K 个 (n, 1) 的源-宿向量 f_k
        p: 共享的单一单位运输成本向量 (m,)
        W_diag: 权重对角线向量 (K,)
        """
        # ---- 1. 获取维度信息 ----
        n, m = A_dense.shape
        K = len(d)
        
        dim_x = m * K
        dim_X = K
        dim_y = dim_x + dim_X
        
        A = sp.csc_matrix(A_dense)
        W = sp.diags(W_diag, format='csc')
        
        # 构造 S 矩阵 (nK x K)
        S = sp.block_diag(S_blocks, format='csc')
        
        # 构造 tilde_p (mK,)
        tilde_p = np.tile(p, K)

        # ---- 2. 构造 P 和 q (目标函数) ----
        # P = diag(0, ..., 0, 2w_1, ..., 2w_K)
        P_x = sp.csc_matrix((dim_x, dim_x))
        P = sp.block_diag([P_x, 2 * W], format='csc')
        
        # q = [tilde_p ; -2Wd]
        q = np.concatenate([tilde_p, -2 * W_diag * d])

        # ---- 3. 构造 G, l, u (约束条件) ----
        
        # a. 流守恒: A_cal * x - S * X = 0
        # A_cal = I_K (kron) A
        A_cal = sp.kron(sp.eye(K), A, format='csc')
        G_eq = sp.hstack([A_cal, -S], format='csc')
        l_eq = np.zeros(n * K)
        u_eq = np.zeros(n * K)

        # b. 容量约束: C_cal * x <= c
        # C_cal = 1_K^T (kron) I_m
        C_cal = sp.kron(np.ones((1, K)), sp.eye(m), format='csc')
        G_cap = sp.hstack([C_cal, sp.csc_matrix((m, dim_X))], format='csc')
        l_cap = -np.inf * np.ones(m)
        u_cap = c

        # c. 变量自身范围约束: x >= 0, 0 <= X <= d
        G_bnd = sp.eye(dim_y, format='csc')
        l_bnd = np.zeros(dim_y)
        u_bnd = np.concatenate([np.inf * np.ones(dim_x), d])

        # 垂直拼接所有约束
        G = sp.vstack([G_eq, G_cap, G_bnd], format='csc')
        l = np.concatenate([l_eq, l_cap, l_bnd])
        u = np.concatenate([u_eq, u_cap, u_bnd])

        # ---- 4. 初始化与求解 osqp ----
        # 创建模型并设置
        model = osqp.OSQP()
        model.setup(P=P, q=q, A=G, l=l, u=u, verbose=True,
                    warm_starting=False,
                    polishing=False,
                    max_iter=200000,
                    # eps_abs=1e-4,
                    # eps_rel=1e-4,
                    # eps_prim_inf=1e-5,
                    # eps_dual_inf=1e-5,
                    ) # 注意 OSQP API 中约束矩阵参数名为 'A'
        # primal,dual=self._generate_osqp_warm_start()
        # model.warm_start(x=primal, y=dual)
        
        # 求解
        results = model.solve()

        # ---- 5. 解析结果 ----
        if results.info.status_val == 1: # 'solved'
            y_opt = results.x
            x_opt = y_opt[:dim_x]
            X_opt = y_opt[dim_x:]
            
            # 恢复出按商品的流量矩阵 (m, K) 形式
            x_matrix = x_opt.reshape((K, m)).T 
            return x_matrix, X_opt
        else:
            print(f"求解失败，状态: {results.info.status}")
            return None, None

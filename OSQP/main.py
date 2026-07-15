import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
#sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "../FlowShrink")))
from mcnf_cuosqp_solver import OSQPSolver
import numpy as np

if __name__ == "__main__":
    
    model=OSQPSolver()
    A_inc, c, d, f_list, p, W = model.create_data(num_nodes=1000, k_neighbors=20, num_commodities=1000, seed=1)
    _n, _m, _K = A_inc.shape[0], A_inc.shape[1], len(d)

    # 运行函数求解
    x_opt, X_opt = model.solve_mcnf_osqp(A_inc, c, d, f_list, p, W)
    
    def calculate_objective(x, X, weight_vector, d, p):
        partial_delivery_penalty=np.sum(weight_vector * np.square(X - d))
        delivery_cost=np.dot(p, np.sum(x.reshape(_m, _K), axis=1))
        result = partial_delivery_penalty + delivery_cost
        return result
    
    print(f"\n=== 节点数: {_n} | 边数: {_m} | 商品数: {_K} ===")
    print(f"OSQP objective: {calculate_objective(x_opt, X_opt, W, d, p)}")

    # if x_opt is not None:
    #     print("\n=== 最优交付量 X ===")
    #     print(X_opt)
    #     print("\n=== 最优商品流向矩阵 x (每列代表一个商品) ===")
    #     print(x_opt)

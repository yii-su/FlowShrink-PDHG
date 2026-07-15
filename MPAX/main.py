import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from mcnf_mpax_solver import MPAXSolver
import numpy as np

if __name__ == "__main__":
    model=MPAXSolver()
    A_inc, c, d, f_list, p, W = model.create_data(num_nodes=1000, k_neighbors=20, num_commodities=1000, seed=3)
    _n, _m, _K = A_inc.shape[0], A_inc.shape[1], len(d)
    
    x_opt, X_opt = model.solve_mcnf_with_mpax(A_inc, c, d, f_list, p, W)
    
    def calculate_objective(x, X, weight_vector, d, p):
        partial_delivery_penalty=np.dot(weight_vector,np.square(X - d))
        p_tilde = np.tile(p, len(d)) # 将 p 重复 K 次，严格对应扁平化的 x
        delivery_cost = np.dot(p_tilde, x)
        result = partial_delivery_penalty + delivery_cost
        return result
    
    print(f"\n=== 节点数: {_n} | 边数: {_m} | 商品数: {_K} ===")
    print(f"MPAX objective: {calculate_objective(x_opt, X_opt, W, d, p)}")
import torch
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import warnings
import FlowShrink.solver as solver
import FlowShrink.utils as utils
warnings.filterwarnings("ignore", category=Warning)


N = 1000
k = 20
K = 500
seed = 1
scale = 300.0
dtype=torch.float64

def calculate_objective(x, X, weight_vector, d, p):
    partial_delivery_penalty=torch.sum(weight_vector * torch.square(X - d))
    delivery_cost=torch.dot(p, torch.sum(x.reshape(M, K), dim=1))
    result = partial_delivery_penalty + delivery_cost
    return result

W_scale=torch.tensor(scale,dtype=dtype)
A_adj = utils.create_base_network(N, k, seed)
A_adj = utils.ensure_weak_connectivity(A_adj, seed)
A, c = utils.adjacency_to_incidence(A_adj)
M=A.shape[1]
commodities = utils.create_commodities(A_adj, K, seed=seed)
capacity = utils.generate_capacity_constraints(A, commodities, 1.0, 5.0, seed=seed)
W = utils.generate_weight(K, "vector", seed)

result_gurobi=solver.solve_mcnf_gurobi_cost(A,c,commodities,capacity,W=W,w_scale=scale)
# x_gurobi=torch.tensor(result_gurobi['x'])
# X_gurobi=torch.tensor(result_gurobi['X'])
print(f"Gurobi total time: {result_gurobi['solve_time']}")
print(f"Gurobi objective: {result_gurobi['objective']}")

#CVXPY
# result_cvxpy=solver.solve_mcnf_cvxpy_cost(A,c,commodities,capacity,W=W,w_scale=scale)
# # x_cvxpy=torch.tensor(result_cvxpy['x'])
# # X_cvxpy=torch.tensor(result_cvxpy['X'])
# print(f"CVXPY total time: {result_cvxpy['solve_time']}")
# print(f"CVXPY objective: {result_cvxpy['objective']}")

import torch
import os
import sys
from rapdhg_warm_start import MCNFPDHGWARMSTART
import warnings

warnings.filterwarnings("ignore", category=Warning)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

N = 100
k = 10
K = 50
seed = 1
scale = 300.0
dtype=torch.float64
device = "cuda:0"
warm_start = True

def calculate_objective(x, X, weight_vector, d, p):
    partial_delivery_penalty=torch.sum(weight_vector * torch.square(X - d))
    delivery_cost=torch.dot(p, torch.sum(x.reshape(M, K), dim=1))
    result = partial_delivery_penalty + delivery_cost
    return result

model = MCNFPDHGWARMSTART(dtype)
_, M = model.create_data(N, k, K, seed=seed)

print(
    f"vertices={N}, neighbors={k}, arcs(edges)={M}, commodities={K}, seed={seed}, warm_start={warm_start}"
)
x0, X0, Y0 = model.make_initials(warm_start=warm_start)
model.pdhg_step_fn = torch.compile(model.pdhg_step_fn, dynamic=True)
x_pdhg, X_pdhg, Y = model.pdhg_solve(x0, X0, Y0)

result=calculate_objective(x_pdhg, X_pdhg, model.W, model.d, model.p)
print(f"PDHG objective: {result}")

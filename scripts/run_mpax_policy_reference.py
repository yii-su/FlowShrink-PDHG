"""Run the repository's MPAX baseline and recheck its returned solution."""
import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "TV-MPAX"))
from tv_mcnf_mpax_solver import TVMCNFMPAXSolver


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--problem", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--max-iter", type=int, default=30000)
    ap.add_argument("--checked-output", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platform_name", args.device)
    from mpax import create_qp, raPDHG, __version__
    from mpax.utils import TerminationStatus
    from mpax.restart import run_restart_scheme
    from mpax.termination import check_termination_criteria

    class CheckedRaPDHG(raPDHG):
        def main_iteration_update(self, state, restart_info, _, scaled, cache, ci):
            stop, status, ci = check_termination_criteria(
                scaled, state, self._termination_criteria, cache, state.numerical_error,
                1., self.optimality_norm, average=True,
                infeasibility_detection=self.infeasibility_detection)

            def advance():
                restarted, info = run_restart_scheme(
                    scaled.scaled_qp, state, restart_info, self._restart_params,
                    self.optimality_norm)
                return self.take_multiple_steps(restarted, scaled.scaled_qp), info

            state, restart_info = jax.lax.cond(stop, lambda: (state, restart_info), advance)
            state.termination_status = status
            return state, restart_info, stop, scaled, cache, ci

    eps_abs, eps_rel = .01, 1e-7
    solver = TVMCNFMPAXSolver(eps_abs=eps_abs, eps_rel=eps_rel)
    with np.load(args.problem, allow_pickle=False) as archive:
        data = dict(archive)
    start = perf_counter()
    Q, c, A, b, G, h, lower, upper, meta = solver.build_qp(data)
    qp = create_qp(Q, c, A, b, G, h, lower, upper, use_sparse_matrix=True)
    jax.block_until_ready(qp.right_hand_side)
    initialized = perf_counter()
    cls = CheckedRaPDHG if args.checked_output else raPDHG
    model = cls(eps_abs=eps_abs, eps_rel=eps_rel, iteration_limit=args.max_iter,
                   verbose=True, jit=True, warm_start=False)
    result = model.optimize(qp)
    z, y = np.asarray(result.primal_solution), np.asarray(result.dual_solution)
    finished = perf_counter()

    az, gz, qz = A @ z, G @ z, Q @ z
    eq_y, ineq_y = y[:len(b)], y[len(b):]
    aty = A.T @ eq_y + G.T @ ineq_y
    grad = c + qz - aty
    reduced = np.maximum(grad, 0) + np.where(np.isfinite(upper), np.minimum(grad, 0), 0)
    def inf(v):
        return float(np.max(np.abs(v), initial=0))
    cap = inf(np.maximum(h - gz, 0))
    bal = inf(b - az)
    box = max(inf(np.maximum(lower-z, 0)), inf(np.maximum(z-upper, 0)))
    rp = max(bal, cap, box)
    rd = max(inf(np.minimum(ineq_y, 0)), inf(grad-reduced))
    pobj = float(c @ z + .5 * (z @ qz))
    finite_upper = np.isfinite(upper)
    dobj = float(np.r_[b, h] @ y - .5 * (z @ qz)
                 + upper[finite_upper] @ np.minimum(reduced[finite_upper], 0))
    offset = eps_abs / eps_rel
    rp_rel = rp / (offset + max(inf(b), inf(h), inf(az), inf(gz)))
    rd_rel = rd / (offset + max(inf(c), inf(qz), inf(aty)))
    gap_rel = abs(pobj-dobj) / (offset + max(abs(pobj), abs(dobj)))
    delivered = np.zeros(meta["q_count"])
    for value, (q, _) in zip(z[meta["y_start"]:], meta["y_keys"]):
        delivered[q] += value
    identity = inf(z[meta["X_start"]:meta["y_start"]] - delivered)
    row = dict(policy="mpax", problem=str(args.problem), version=__version__,
               checked_output=args.checked_output, device=str(jax.devices()[0]), eps_abs=eps_abs, eps_rel=eps_rel,
               variables=meta["variable_count"], iterations=int(result.iteration_count) + int(args.checked_output),
               status=TerminationStatus(int(result.termination_status)).name,
               converged=max(rp_rel, rd_rel, gap_rel) < eps_rel,
               build_s=initialized-start, solver_s=finished-initialized,
               first_e2e_s=finished-start, timing_info=result.timing_info,
               selected="average", rp_inf=rp, rd_inf=rd, gap_abs=abs(pobj-dobj),
               rp_rel=rp_rel, rd_rel=rd_rel, gap_rel=gap_rel, balance_max=bal,
               capacity_max=cap, identity_max=identity, bounds_max=box,
               objective=pobj+float(data["unmet_weight"] @ (data["batch_demand"]**2)),
               reported_rp_rel=float(result.relative_primal_residual_norm),
               reported_rd_rel=float(result.relative_dual_residual_norm),
               reported_gap_rel=float(result.relative_optimality_gap))
    args.output.write_text(json.dumps(row, indent=2, default=float) + "\n")
    print("RESULT", json.dumps(row, default=float), flush=True)


if __name__ == "__main__":
    main()

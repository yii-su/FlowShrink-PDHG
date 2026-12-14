"""Matrix-free GPU PDHG solver for the TV-MCNF quadratic program.

Only feasible (edge, batch, departure-time) flow variables are stored. The
time-expanded balance and in-transit capacity operators use scatter/gather
operations and do not construct large matrices.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Optional
import numpy as np
import torch


DEFAULT_PWEIGHT_LOG_STEP = 0.05


class TVMCNFPDHG:
    """PDHG for TV-MCNF with release times, deadlines, and transit times."""

    def __init__(self, dtype=torch.float32, device="cuda:0",
                 pweight_log_step=DEFAULT_PWEIGHT_LOG_STEP):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64")
        if not isfinite(pweight_log_step) or pweight_log_step < 0:
            raise ValueError("pweight_log_step must be finite and nonnegative")
        self.dtype = dtype
        self.weight_update_scaling = float(pweight_log_step)
        self._ready = False

    def _tensor(self, value, dtype=None):
        return torch.as_tensor(value, dtype=dtype or self.dtype, device=self.device)

    def create_data_from_problem(self, problem: dict):
        """Accept the same validated problem mapping loaded by MOSEK."""
        required = ("num_nodes", "edge_src", "edge_dst", "edge_cost",
                    "edge_capacity", "travel_time", "batch_src", "batch_dst",
                    "batch_demand", "batch_commodity", "release_time",
                    "deadline", "unmet_weight", "horizon")
        missing = set(required) - set(problem)
        if missing:
            raise ValueError(f"problem is missing keys: {sorted(missing)}")
        costs = np.asarray(problem["edge_cost"])
        return self.create_data_from_arrays(
            **{key: problem[key] for key in required if key != "edge_cost"},
            edge_cost=costs[:, 0] if costs.ndim == 2 else costs,
            edge_cost_time=costs if costs.ndim == 2 else None)

    def create_data_from_arrays(
        self, num_nodes: int, edge_src, edge_dst, edge_cost, edge_capacity,
        travel_time, batch_src, batch_dst, batch_demand, batch_commodity=None,
        release_time=None, deadline=None, unmet_weight=None,
        horizon: Optional[int] = None, edge_cost_time=None,
    ):
        """Load data and create compressed feasible-variable indices.

        ``travel_time`` is ``(M,K)`` and ``batch_commodity`` maps Q batches to
        columns. Capacities are ``(M,H)`` or ``(H,M)``; costs are ``(M,)``,
        ``(M,H)`` or ``(H,M)``.
        """
        src, dst = np.asarray(edge_src, dtype=np.int64).reshape(-1), np.asarray(edge_dst, dtype=np.int64).reshape(-1)
        M = src.size
        if M == 0 or dst.size != M:
            raise ValueError("edge_src and edge_dst must have equal nonzero length")
        if np.any(src < 0) or np.any(dst < 0) or np.any(src >= num_nodes) or np.any(dst >= num_nodes):
            raise ValueError("edge endpoints are outside [0, num_nodes)")
        bsrc, bdst = np.asarray(batch_src, dtype=np.int64).reshape(-1), np.asarray(batch_dst, dtype=np.int64).reshape(-1)
        demand = np.asarray(batch_demand, dtype=np.float64).reshape(-1)
        Q = demand.size
        if Q == 0 or bsrc.size != Q or bdst.size != Q:
            raise ValueError("batch arrays must have equal nonzero length")
        if np.any(bsrc < 0) or np.any(bdst < 0) or np.any(bsrc >= num_nodes) or np.any(bdst >= num_nodes) or np.any(bsrc == bdst):
            raise ValueError("invalid batch endpoints")
        if np.any(demand < 0):
            raise ValueError("batch demands must be nonnegative")

        tau_all = np.asarray(travel_time, dtype=np.int64)
        if tau_all.ndim == 1:
            tau_all = tau_all[:, None]
        if tau_all.shape[0] != M or np.any(tau_all < 1):
            raise ValueError("travel_time must have shape (M,K) and positive entries")
        if batch_commodity is None:
            if tau_all.shape[1] not in (1, Q):
                raise ValueError("batch_commodity is required for multiple profiles")
            qk = np.zeros(Q, dtype=np.int64) if tau_all.shape[1] == 1 else np.arange(Q)
        else:
            qk = np.asarray(batch_commodity, dtype=np.int64).reshape(-1)
            if qk.size != Q or np.any(qk < 0) or np.any(qk >= tau_all.shape[1]):
                raise ValueError("invalid batch_commodity")
        tau_q = tau_all[:, qk]

        cap = np.asarray(edge_capacity, dtype=np.float64)
        if cap.ndim != 2 or (cap.shape[0] != M and cap.shape[1] != M):
            raise ValueError("edge_capacity must be (M,H) or (H,M)")
        cap_mh = cap if cap.shape[0] == M else cap.T
        H = cap_mh.shape[1] if horizon is None else int(horizon)
        if H <= 0 or cap_mh.shape[1] < H or np.any(cap_mh[:, :H] < 0):
            raise ValueError("invalid horizon or capacities")
        cap_mh = cap_mh[:, :H]
        release = np.zeros(Q, dtype=np.int64) if release_time is None else np.asarray(release_time, dtype=np.int64).reshape(-1)
        due = np.full(Q, H, dtype=np.int64) if deadline is None else np.asarray(deadline, dtype=np.int64).reshape(-1)
        if release.size != Q or due.size != Q or np.any(release < 0) or np.any(due < release) or np.any(due > H):
            raise ValueError("require 0 <= release <= deadline <= horizon")
        weights = np.ones(Q, dtype=np.float64) if unmet_weight is None else np.asarray(unmet_weight, dtype=np.float64).reshape(-1)
        if weights.size != Q or np.any(weights <= 0):
            raise ValueError("unmet_weight must be positive per batch")

        # Build compressed indices batch/time-wise, avoiding a dense H*M*Q mask.
        ti_parts, ei_parts, qi_parts = [], [], []
        for q in range(Q):
            for t in range(int(release[q]), int(due[q]) + 1):
                edges = np.flatnonzero(t + tau_q[:, q] <= min(int(due[q]), H))
                if edges.size:
                    ti_parts.append(np.full(edges.size, t, dtype=np.int64))
                    ei_parts.append(edges)
                    qi_parts.append(np.full(edges.size, q, dtype=np.int64))
        ti = np.concatenate(ti_parts) if ti_parts else np.empty(0, dtype=np.int64)
        ei = np.concatenate(ei_parts) if ei_parts else np.empty(0, dtype=np.int64)
        qi = np.concatenate(qi_parts) if qi_parts else np.empty(0, dtype=np.int64)
        if ti.size == 0:
            raise ValueError("no feasible departure variables")
        self.N, self.M, self.Q, self.H, self.I = int(num_nodes), M, Q, H, int(ti.size)
        self.edge_src, self.edge_dst = self._tensor(src, torch.long), self._tensor(dst, torch.long)
        self.batch_src, self.batch_dst = self._tensor(bsrc, torch.long), self._tensor(bdst, torch.long)
        self.release, self.deadline = self._tensor(release, torch.long), self._tensor(due, torch.long)
        self.d, self.W = self._tensor(demand), self._tensor(weights)
        self.tau = self._tensor(tau_q, torch.long)
        self.x_t, self.x_e, self.x_q = self._tensor(ti, torch.long), self._tensor(ei, torch.long), self._tensor(qi, torch.long)
        self.x_tau = self.tau[self.x_e, self.x_q]
        self.x_end_time = self.x_t + self.x_tau
        state_size = (H + 1) * self.N
        self.x_src_node = self.edge_src[self.x_e]
        self.x_dst_node = self.edge_dst[self.x_e]
        self.x_src_state = self.x_q * state_size + self.x_t * self.N + self.x_src_node
        self.x_dst_state = self.x_q * state_size + self.x_end_time * self.N + self.x_dst_node
        self.source_state = (torch.arange(self.Q, device=self.device) * state_size
                             + self.release * self.N + self.batch_src)
        self.capacity_start = self.x_t * self.M + self.x_e
        self.capacity_end = self.x_end_time * self.M + self.x_e

        p = np.asarray(edge_cost_time if edge_cost_time is not None else edge_cost, dtype=np.float64)
        if p.ndim == 1:
            if p.size != M:
                raise ValueError("edge_cost must have length M")
            self.p = self._tensor(p[ei])
        else:
            if p.shape == (H, M):
                p = p.T
            if p.shape[0] != M or p.shape[1] < H:
                raise ValueError("time costs must be (M,H) or (H,M)")
            self.p = self._tensor(p[ei, np.minimum(ti, H - 1)])
        self.c = self._tensor(cap_mh.T.reshape(-1))

        yq_parts, yt_parts = [], []
        for q in range(Q):
            times = np.arange(int(release[q]), int(due[q]) + 1, dtype=np.int64)
            yq_parts.append(np.full(times.size, q, dtype=np.int64))
            yt_parts.append(times)
        yq, yt = np.concatenate(yq_parts), np.concatenate(yt_parts)
        self.J = int(yq.size)
        self.y_q, self.y_t = self._tensor(yq, torch.long), self._tensor(yt, torch.long)
        self.y_dst_node = self.batch_dst[self.y_q]
        self.y_state = self.y_q * state_size + self.y_t * self.N + self.y_dst_node
        # Reuse the large operator workspaces across PDHG and residual calls.
        self._balance_buffer = torch.empty(
            self.Q * (self.H + 1) * self.N, device=self.device, dtype=self.dtype)
        self._capacity_diff_buffer = torch.empty(
            (self.H + 1) * self.M, device=self.device, dtype=self.dtype)
        self._ready = True
        self._setup_preconditioners()
        return self.N, self.M, self.Q, self.H, self.I, self.J

    def _balance(self, x, X, y):
        out = self._balance_buffer
        out.zero_()
        out.index_add_(0, self.x_src_state, x, alpha=-1)
        out.index_add_(0, self.x_dst_state, x)
        out.index_add_(0, self.source_state, X)
        out.index_add_(0, self.y_state, y, alpha=-1)
        return out

    def _capacity(self, x):
        diff = self._capacity_diff_buffer
        diff.zero_()
        diff.index_add_(0, self.capacity_start, x)
        diff.index_add_(0, self.capacity_end, x, alpha=-1)
        return diff.view(self.H + 1, self.M).cumsum(dim=0)[:self.H].reshape(-1)

    def _capacity_transpose(self, lam):
        prefix = torch.nn.functional.pad(lam.view(self.H, self.M).cumsum(dim=0), (0, 0, 1, 0))
        return prefix[self.x_end_time, self.x_e] - prefix[self.x_t, self.x_e]

    def _setup_preconditioners(self):
        # Absolute column sums of [B S -D; C], then absolute row sums.
        self.tx0 = 1.0 / (2.0 + self.x_tau.to(self.dtype))
        self.tX0 = torch.full((self.Q,), 0.5, device=self.device, dtype=self.dtype)
        self.ty0 = torch.ones(self.J, device=self.device, dtype=self.dtype)
        rows = torch.zeros(self.Q * (self.H + 1) * self.N, device=self.device, dtype=self.dtype)
        one = torch.ones(self.I, device=self.device, dtype=self.dtype)
        rows.scatter_add_(0, self.x_src_state, one)
        rows.scatter_add_(0, self.x_dst_state, one)
        rows.scatter_add_(0, self.source_state, torch.ones(self.Q, device=self.device, dtype=self.dtype))
        rows.scatter_add_(0, self.y_state, torch.ones(self.J, device=self.device, dtype=self.dtype))
        self.snu0 = 1.0 / rows.clamp_min(1.0)
        self.slam0 = 1.0 / self._capacity(one).clamp_min(1.0)
        self.p_norm = torch.linalg.vector_norm(self.p)
        self.linear_X = -2 * self.W * self.d
        self.cost_scale_inf = torch.maximum(self.p.abs().amax(), self.linear_X.abs().amax())
        self.cap_scale_inf = self.c.amax()

        # Keep two fixed demand quantile groups for verbose diagnostics.  The
        # masks are batch-sized (rather than flow-sized), so they add little
        # memory even for the large TEN instances.  The P90--P99 group and the
        # P99+ group make it possible to see whether large demands dominate a
        # residual without changing the solver updates.
        q90, q99 = torch.quantile(self.d, torch.tensor(
            (0.90, 0.99), device=self.device, dtype=self.dtype))
        self.large_demand_masks = (
            (self.d >= q90) & (self.d < q99),
            self.d >= q99,
        )
        self.large_demand_quantiles = (q90, q99)

    def _demand_group_indices(self):
        return tuple(mask.nonzero(as_tuple=True)[0] for mask in self.large_demand_masks)

    def demand_group_metadata(self, groups=None):
        """Groups use original demand; ties at P99 belong to P99+."""
        if groups is None:
            groups = self._demand_group_indices()
        p90, p99 = torch.stack(self.large_demand_quantiles).tolist()
        return {
            "p90_p99": {"lower_inclusive": p90, "upper_exclusive": p99,
                        "count": groups[0].numel()},
            "p99_plus": {"lower_inclusive": p99, "upper_exclusive": None,
                         "count": groups[1].numel()},
        }

    def _batch_residual_details(self, groups, balance, rx, rX, ry, X, y):
        flow_q = torch.linalg.vector_norm(balance.view(self.Q, -1), dim=1)
        dual_sq_q = torch.zeros_like(self.d).index_add_(0, self.x_q, rx.square())
        dual_sq_q.add_(rX.square()).index_add_(0, self.y_q, ry.square())
        delivered_q = torch.zeros_like(self.d).index_add_(0, self.y_q, y)
        details = {}
        for label, ids in zip(("p90_p99", "p99_plus"), groups):
            sent, delivered = X[ids], delivered_q[ids]
            details.update({
                f"large_{label}_flow_abs": torch.linalg.vector_norm(flow_q[ids]),
                f"large_{label}_dual_abs": dual_sq_q[ids].sum().sqrt(),
                f"large_{label}_dual_X_abs": torch.linalg.vector_norm(rX[ids]),
                f"large_{label}_dispatch_delivery_gap_abs":
                    torch.linalg.vector_norm(sent - delivered),
                f"large_{label}_dispatched": sent.sum(),
                f"large_{label}_delivered": delivered.sum(),
                f"large_{label}_demand": self.d[ids].sum(),
            })
        return details

    def _weight_balance_ratio(self, x, X, y, nu, cap_dual_x, balance, load, cap_violation_max):
        """Compare normalized feasibility and projected stationarity at the current point."""
        balance_inf = balance.abs().amax()
        primal_scale = torch.stack((self.cap_scale_inf, load.abs().amax(), balance_inf)).amax()
        primal = torch.maximum(balance_inf, cap_violation_max) / (1 + primal_scale)

        kx = nu[self.x_dst_state] - nu[self.x_src_state] + cap_dual_x
        kX, ky = nu[self.source_state], -nu[self.y_state]
        qX = 2 * self.W * X
        dual_scale = torch.stack((self.cost_scale_inf, qX.abs().amax(),
                                  kx.abs().amax(), kX.abs().amax(), ky.abs().amax())).amax()
        # A stationary point can have a nonzero gradient on an active bound.
        sx = torch.minimum(self.p + kx, x / self.tx0).abs().amax()
        sX = (self.linear_X + qX + kX).maximum((X - self.d) / self.tX0)
        sX = sX.minimum(X / self.tX0).abs().amax()
        sy = torch.minimum(ky, y / self.ty0).abs().amax()
        dual = torch.stack((sx, sX, sy)).amax() / (1 + dual_scale)
        return primal / dual.clamp_min(1e-12)

    def make_initials(self):
        if not self._ready:
            raise RuntimeError("call create_data_from_arrays first")
        return tuple(torch.zeros(n, device=self.device, dtype=self.dtype) for n in (self.I, self.Q, self.J, self.Q * (self.H + 1) * self.N, self.H * self.M))

    def objective(self, x, X):
        return torch.sum(self.W * (X - self.d).square()) + torch.dot(self.p, x)

    def pdhg_step_fn(self, x, X, y, nu, lam, xb, Xb, yb, sigma, tau, rho):
        """One tensor-only PDHG iteration, suitable for torch.compile."""
        nu_new = nu + (sigma * self.snu0) * self._balance(xb, Xb, yb)
        cap = self._capacity(xb)
        lam_new = torch.clamp(lam + (sigma * self.slam0) * (cap - self.c), min=0)
        grad_x = (nu_new[self.x_dst_state] - nu_new[self.x_src_state]
                  + self._capacity_transpose(lam_new))
        grad_X = nu_new[self.source_state]
        grad_y = -nu_new[self.y_state]
        x_new = torch.clamp(x - (tau * self.tx0) * (grad_x + self.p), min=0)
        tx = tau * self.tX0
        X_new = ((X - tx * grad_X + 2 * tx * self.W * self.d)
                 / (1 + 2 * tx * self.W)).clamp_min(0).minimum(self.d)
        y_new = torch.clamp(y - (tau * self.ty0) * grad_y, min=0)
        xb_new = x_new + rho * (x_new - x)
        Xb_new = X_new + rho * (X_new - X)
        yb_new = y_new + rho * (y_new - y)
        return (x_new, X_new, y_new, nu_new, lam_new,
                xb_new, Xb_new, yb_new)

    @torch.no_grad()
    def pdhg_solve(self, initials=None, max_iter=100000, tol=1e-2, check_interval=100,
                   eta=0.95, verbose=True, overrelax_rho=1.0, residual_mode="abs",
                   checkpoint_callback=None):
        """Solve; optionally pass a scalar diagnostic record to the callback at each check."""
        if not self._ready:
            raise RuntimeError("call create_data_from_arrays first")
        if residual_mode not in {"rel", "abs"}:
            raise ValueError("residual_mode must be rel or abs")
        if max_iter < 1 or check_interval < 1 or tol <= 0 or eta <= 0:
            raise ValueError("max_iter, check_interval, tol and eta must be positive")
        vals = self.make_initials() if initials is None else initials
        x, X, y, nu, lam = tuple(v.to(self.device, self.dtype) for v in vals)
        xb, Xb, yb = x.clone(), X.clone(), y.clone()
        eta_t = torch.tensor(eta, device=self.device, dtype=self.dtype)
        rho_t = torch.tensor(overrelax_rho, device=self.device, dtype=self.dtype)
        tau = sigma = eta_t
        pweight = torch.ones((), device=self.device, dtype=self.dtype)
        best = torch.full((), float("inf"), device=self.device, dtype=self.dtype)
        scaling = torch.tensor(self.weight_update_scaling, device=self.device, dtype=self.dtype).exp()
        inverse_scaling = scaling.reciprocal()
        one = torch.ones_like(pweight)
        converged = False
        last = None
        last_detail = None
        track_details = verbose or checkpoint_callback is not None
        groups = self._demand_group_indices() if track_details else None
        if verbose:
            print("DemandGroups " + json.dumps(self.demand_group_metadata(groups)), flush=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        solve_started = perf_counter()
        for it in range(max_iter):
            (x_new, X_new, y_new, nu_new, lam_new,
             xb_new, Xb_new, yb_new) = self.pdhg_step_fn(
                x, X, y, nu, lam, xb, Xb, yb, sigma, tau, rho_t)

            if it % check_interval == 0 or it == max_iter - 1:
                bal_new = self._balance(x_new, X_new, y_new)
                cap_new = self._capacity(x_new)
                cap_slack = cap_new - self.c
                cap_violation = cap_slack.clamp_min(0)
                rp_flow_sq = torch.dot(bal_new, bal_new)
                rp_capacity_sq = torch.dot(cap_violation, cap_violation)
                rp_abs = torch.sqrt(rp_flow_sq + rp_capacity_sq)
                dnu, dlam = nu_new - nu, lam_new - lam
                ktx = (dnu[self.x_dst_state] - dnu[self.x_src_state]
                       + self._capacity_transpose(dlam))
                ktX = dnu[self.source_state]
                kty = -dnu[self.y_state]
                rx = x_new - x
                rx.div_(tau * self.tx0).add_(ktx)
                rX = X_new - X
                rX.div_(tau * self.tX0).add_(ktX)
                ry = y_new - y
                ry.div_(tau * self.ty0).add_(kty)
                rd_x_abs = torch.linalg.vector_norm(rx)
                rd_X_abs = torch.linalg.vector_norm(rX)
                rd_y_abs = torch.linalg.vector_norm(ry)
                rd_abs = torch.sqrt(rd_x_abs.square() + rd_X_abs.square()
                                    + rd_y_abs.square())
                if track_details:
                    detail = {
                        "rp_flow_abs": rp_flow_sq.sqrt(),
                        "rp_capacity_abs": rp_capacity_sq.sqrt(),
                        "rd_x_abs": rd_x_abs,
                        "rd_X_abs": rd_X_abs,
                        "rd_y_abs": rd_y_abs,
                    }
                    detail.update(self._batch_residual_details(
                        groups, bal_new, rx, rX, ry, X_new, y_new))
                del rx, rX, ry, ktx, ktX, kty
                cap_dual_x = None
                if residual_mode == "abs":
                    rp, rd = rp_abs, rd_abs
                else:
                    rp_scale = (torch.linalg.vector_norm(bal_new)
                                + torch.linalg.vector_norm(cap_new)).clamp_min(1)
                    cap_dual_x = self._capacity_transpose(lam_new)
                    rd_scale = (self.p_norm + torch.linalg.vector_norm(cap_dual_x)).clamp_min(1)
                    rp, rd = rp_abs / rp_scale, rd_abs / rd_scale
                cap_v = cap_violation.max()
                last = (rp, rd, cap_v)
                current = torch.maximum(rp, rd)
                worsening = current > best * 1.05
                # Decide both checkpoint branches with one host synchronization.
                worsening, converged_now = torch.stack((
                    worsening, (rp < tol) & (rd < tol))).tolist()
                if worsening:
                    xb_new, Xb_new, yb_new = x_new, X_new, y_new
                best = torch.minimum(best, current)
                if track_details:
                    stats = {"primal": rp, "dual": rd, "capacity_violation": cap_v,
                             "objective": self.objective(x_new, X_new), "pweight": pweight,
                             **detail}
                    stats = dict(zip(stats, torch.stack(tuple(stats.values())).tolist()))
                    last_detail = {key: stats[key] for key in detail}
                    if verbose:
                        print(f"Iter {it + 1:7d} | r_p={stats['primal']:.3e} "
                              f"| r_d={stats['dual']:.3e} "
                              f"| cap={stats['capacity_violation']:.3e} "
                              f"| obj={stats['objective']:.6e} | pweight={stats['pweight']:.3e}",
                              flush=True)
                        print(f"ResidualDetail iter={it + 1:7d} | " + " | ".join(
                            f"{key}={value:.3e}" for key, value in last_detail.items()),
                            flush=True)
                    if checkpoint_callback is not None:
                        checkpoint_callback({"iteration": it + 1, **stats})
                # The same checkpoint transfer also decides early stopping.
                if converged_now:
                    converged = True
                    # Return the same iterate whose residuals and objective were checked.
                    x, X, y, nu, lam = x_new, X_new, y_new, nu_new, lam_new
                    break
                if self.weight_update_scaling > 0 and it < max_iter - 1:
                    if cap_dual_x is None:
                        cap_dual_x = self._capacity_transpose(lam_new)
                    ratio = self._weight_balance_ratio(
                        x_new, X_new, y_new, nu_new, cap_dual_x, bal_new, cap_new, cap_v)
                    multiplier = torch.where(ratio > 1.25, scaling,
                                             torch.where(ratio < 0.8, inverse_scaling, one))
                    pweight = (pweight * multiplier).clamp(1e-5, 1e5)
                    tau, sigma = eta_t / pweight, eta_t * pweight
                del cap_dual_x
            x, X, y, nu, lam = x_new, X_new, y_new, nu_new, lam_new
            xb, Xb, yb = xb_new, Xb_new, yb_new
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        solve_time = perf_counter() - solve_started
        rp, rd, cap_v = last
        info = {"primal": rp.item(), "dual": rd.item(),
                "capacity_violation": cap_v.item(),
                "objective": self.objective(x, X).item(),
                "iterations": it + 1, "converged": converged,
                "solver_time_s": solve_time}
        if last_detail is not None:
            info.update(last_detail)
        if verbose:
            print(f"{'Converged' if converged else 'Stopped'} after {info['iterations']} iterations: {info}")
        return x, X, y, nu.view(self.Q, self.H + 1, self.N), lam.view(self.H, self.M), info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--problem", type=Path, required=True,
                        help="NPZ problem produced by abilene_problem.py")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--max-iter", type=int, default=100000)
    parser.add_argument("--tol", type=float, default=1e-2)
    parser.add_argument("--check-interval", type=int, default=100)
    parser.add_argument("--eta", type=float, default=0.95)
    parser.add_argument("--pweight-log-step", type=float, default=DEFAULT_PWEIGHT_LOG_STEP,
                        help="log(pweight) step for normalized balancing (0 disables adaptation)")
    parser.add_argument("--verbose", action="store_true",
                        help="print iteration progress at each residual check")
    args = parser.parse_args()
    if not isfinite(args.pweight_log_step) or args.pweight_log_step < 0:
        parser.error("pweight-log-step must be finite and nonnegative")
    started = perf_counter()
    problem_spec = importlib.util.spec_from_file_location(
        "abilene_problem", Path(__file__).with_name("abilene_problem.py"))
    problem_module = importlib.util.module_from_spec(problem_spec)
    assert problem_spec.loader is not None
    problem_spec.loader.exec_module(problem_module)
    data = problem_module.load_problem(args.problem)
    metadata = json.loads(str(data["metadata_json"]))
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    solver = TVMCNFPDHG(dtype=dtype, device=args.device, pweight_log_step=args.pweight_log_step)
    solver.create_data_from_problem(data)
    print(f"Problem={args.problem} factor={metadata.get('factor')} seed={metadata.get('seed')} "
          f"N={data['num_nodes']} M={len(data['edge_src'])} Q={len(data['batch_demand'])} "
          f"H={data['horizon']} device={args.device} "
          f"pweight_balance=normalized pweight_log_step={args.pweight_log_step}",
          flush=args.verbose)
    x, X, y, _, _, info = solver.pdhg_solve(
        max_iter=args.max_iter, tol=args.tol, check_interval=args.check_interval,
        eta=args.eta, verbose=args.verbose)
    objective = info["objective"]
    delivered = X.sum().item()
    total = solver.d.sum().item()
    print(f"objective={objective:.12g} delivered={delivered:.8g}/{total:.8g} "
          f"delivery_rate={delivered/max(total, 1e-30):.6f} "
          f"iterations={info['iterations']} converged={info['converged']} "
          f"primal_residual={info['primal']:.3e} dual_residual={info['dual']:.3e}")
    print(f"solver_time_s={info['solver_time_s']:.6f} end_to_end_time_s={perf_counter()-started:.6f}")

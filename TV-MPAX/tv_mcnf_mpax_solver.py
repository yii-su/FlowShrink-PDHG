"""Sparse MPAX model for the time-varying MCNF formulation."""
from __future__ import annotations

from time import perf_counter
from math import isfinite

import numpy as np
import scipy.sparse as sp


DEFAULT_EPS_ABS = 1e-2
DEFAULT_EPS_REL = 1e-7


def checked_ra_pdhg():
    """Make raPDHG return the average that was tested for termination."""
    import jax
    from mpax import raPDHG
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

        def optimize(self, *args, **kwargs):
            result = super().optimize(*args, **kwargs)
            # The upstream result subtracts one from the actual step count.
            return result._replace(iteration_count=result.iteration_count + 1)

    return CheckedRaPDHG


class TVMCNFMPAXSolver:
    """Assemble and solve TV-MCNF as a sparse convex quadratic program."""

    def __init__(self, eps_abs: float = DEFAULT_EPS_ABS, eps_rel: float = DEFAULT_EPS_REL,
                 iteration_limit: int = 2_147_483_647, verbose: bool = True,
                 jit: bool = True):
        if not all(isfinite(v) and v > 0 for v in (eps_abs, eps_rel)) or iteration_limit <= 0:
            raise ValueError("solver tolerances and iteration_limit must be positive")
        self.eps_abs = float(eps_abs)
        self.eps_rel = float(eps_rel)
        self.iteration_limit = int(iteration_limit)
        self.verbose = bool(verbose)
        self.jit = bool(jit)

    @staticmethod
    def variable_indices(data: dict):
        """Return feasible ``(edge,batch,departure)`` and ``(batch,time)`` keys.

        A departure is retained only when it can arrive by the batch deadline
        and the horizon. This matches the TV-PDHG and MOSEK implementations.
        """
        m = len(data["edge_src"])
        horizon = int(data["horizon"])
        x_keys = []
        travel_time = np.asarray(data["travel_time"], dtype=np.int64)
        for q in range(len(data["batch_demand"])):
            release = int(data["release_time"][q])
            deadline = int(data["deadline"][q])
            commodity = int(data["batch_commodity"][q])
            arrival_limit = min(deadline, horizon)
            for t in range(release, deadline + 1):
                if t >= arrival_limit:
                    continue
                for e in np.flatnonzero(t + travel_time[:, commodity] <= arrival_limit):
                    x_keys.append((int(e), q, t))
        y_keys = [(q, t)
                  for q in range(len(data["batch_demand"]))
                  for t in range(int(data["release_time"][q]),
                                 int(data["deadline"][q]) + 1)]
        return x_keys, y_keys

    @staticmethod
    def _validate(data: dict) -> None:
        required = ("num_nodes", "edge_src", "edge_dst", "edge_cost",
                    "edge_capacity", "travel_time", "batch_src", "batch_dst",
                    "batch_demand", "batch_commodity", "release_time", "deadline",
                    "unmet_weight", "horizon")
        missing = set(required).difference(data)
        if missing:
            raise ValueError(f"problem is missing keys: {sorted(missing)}")
        n, h = int(data["num_nodes"]), int(data["horizon"])
        src = np.asarray(data["edge_src"], dtype=np.int64)
        dst = np.asarray(data["edge_dst"], dtype=np.int64)
        cost = np.asarray(data["edge_cost"], dtype=np.float64)
        cap = np.asarray(data["edge_capacity"], dtype=np.float64)
        travel = np.asarray(data["travel_time"], dtype=np.int64)
        demand = np.asarray(data["batch_demand"], dtype=np.float64)
        q = demand.size
        m = src.size
        if n < 1 or h < 1 or m == 0 or dst.shape != (m,):
            raise ValueError("invalid graph size or horizon")
        if np.any(src < 0) or np.any(dst < 0) or np.any(src >= n) or np.any(dst >= n):
            raise ValueError("edge endpoints are outside the graph")
        if cost.shape != (m, h) or cap.shape != (m, h):
            raise ValueError("edge_cost and edge_capacity must have shape (M,H)")
        if travel.ndim != 2 or travel.shape[0] != m or np.any(travel < 1):
            raise ValueError("travel_time must have shape (M,K) and positive entries")
        if not np.isfinite(cost).all() or np.any(cost < 0):
            raise ValueError("edge_cost must be finite and nonnegative")
        if not np.isfinite(cap).all() or np.any(cap < 0):
            raise ValueError("edge_capacity must be finite and nonnegative")
        if q == 0 or not np.isfinite(demand).all() or np.any(demand <= 0):
            raise ValueError("batch_demand must contain finite positive values")
        for key in ("batch_src", "batch_dst", "batch_commodity", "release_time",
                    "deadline", "unmet_weight"):
            if np.asarray(data[key]).shape != (q,):
                raise ValueError(f"{key} must have Q entries")
        bsrc = np.asarray(data["batch_src"], dtype=np.int64)
        bdst = np.asarray(data["batch_dst"], dtype=np.int64)
        qk = np.asarray(data["batch_commodity"], dtype=np.int64)
        release = np.asarray(data["release_time"], dtype=np.int64)
        deadline = np.asarray(data["deadline"], dtype=np.int64)
        weight = np.asarray(data["unmet_weight"], dtype=np.float64)
        if (np.any(bsrc < 0) or np.any(bdst < 0) or np.any(bsrc >= n)
                or np.any(bdst >= n) or np.any(bsrc == bdst)):
            raise ValueError("invalid batch source or destination")
        if np.any(qk < 0) or np.any(qk >= travel.shape[1]):
            raise ValueError("batch_commodity is outside travel_time profiles")
        if np.any(release < 0) or np.any(deadline < release) or np.any(deadline > h):
            raise ValueError("require 0 <= release_time <= deadline <= horizon")
        if not np.isfinite(weight).all() or np.any(weight <= 0):
            raise ValueError("unmet_weight must be finite and positive")

    def build_qp(self, data: dict):
        """Build MPAX's ``(Q,c,A,b,G,h,l,u)`` sparse-QP arguments."""
        self._validate(data)
        m = len(data["edge_src"])
        horizon = int(data["horizon"])
        q_count = len(data["batch_demand"])
        x_keys, y_keys = self.variable_indices(data)
        x_count, y_count = len(x_keys), len(y_keys)
        x_start, X_start, y_start = 0, x_count, x_count + q_count
        variable_count = x_count + q_count + y_count
        # Number only the non-tautological space-time balance rows.
        states = {}
        for e, q, t in x_keys:
            tau = int(data["travel_time"][e, data["batch_commodity"][q]])
            src_state = (q, t, int(data["edge_src"][e]))
            dst_state = (q, t + tau, int(data["edge_dst"][e]))
            states.setdefault(src_state, len(states))
            states.setdefault(dst_state, len(states))
        for q in range(q_count):
            key = (q, int(data["release_time"][q]), int(data["batch_src"][q]))
            states.setdefault(key, len(states))
        for q, t in y_keys:
            key = (q, t, int(data["batch_dst"][q]))
            states.setdefault(key, len(states))
        equality_count = len(states)

        # Bx + SX - Dy = 0: net inflow is positive at the destination.
        row_parts, col_parts, val_parts = [], [], []
        x_i = np.arange(x_count, dtype=np.int64)
        x_rows_src = np.empty(x_count, dtype=np.int64)
        x_rows_dst = np.empty(x_count, dtype=np.int64)
        for i, (e, q, t) in enumerate(x_keys):
            tau = int(data["travel_time"][e, data["batch_commodity"][q]])
            x_rows_src[i] = states[q, t, int(data["edge_src"][e])]
            x_rows_dst[i] = states[q, t + tau, int(data["edge_dst"][e])]
        row_parts.extend((x_rows_src, x_rows_dst))
        col_parts.extend((x_i, x_i))
        val_parts.extend((-np.ones(x_count), np.ones(x_count)))

        source_rows = np.fromiter(
            (states[q, int(data["release_time"][q]), int(data["batch_src"][q])]
             for q in range(q_count)), dtype=np.int64, count=q_count)
        batch_ids = np.arange(q_count, dtype=np.int64)
        row_parts.append(source_rows)
        col_parts.append(X_start + batch_ids)
        val_parts.append(np.ones(q_count))

        delivery_rows = np.fromiter(
            (states[q, t, int(data["batch_dst"][q])] for q, t in y_keys),
            dtype=np.int64, count=y_count)
        y_ids = np.arange(y_count, dtype=np.int64)
        row_parts.append(delivery_rows)
        col_parts.append(y_start + y_ids)
        val_parts.append(-np.ones(y_count))
        A = sp.coo_matrix(
            (np.concatenate(val_parts), (np.concatenate(row_parts),
                                          np.concatenate(col_parts))),
            shape=(equality_count, variable_count), dtype=np.float64).tocsc()
        b = np.zeros(equality_count, dtype=np.float64)
        del states

        # Cx <= c becomes -Cx >= -c, as required by MPAX's Gz >= h API.
        cap_rows, cap_cols = [], []
        for i, (e, q, t) in enumerate(x_keys):
            tau = int(data["travel_time"][e, data["batch_commodity"][q]])
            for theta in range(t, t + tau):
                cap_rows.append(theta * m + e)
                cap_cols.append(i)
        C = sp.coo_matrix(
            (np.ones(len(cap_rows), dtype=np.float64), (cap_rows, cap_cols)),
            shape=(m * horizon, variable_count), dtype=np.float64).tocsc()
        G = -C
        h = -np.asarray(data["edge_capacity"], dtype=np.float64).T.reshape(-1)

        # 1/2 z'Qz + c'z equals the stated objective up to constant w'd^2.
        weights = np.asarray(data["unmet_weight"], dtype=np.float64)
        demand = np.asarray(data["batch_demand"], dtype=np.float64)
        q_diag = np.arange(X_start, X_start + q_count, dtype=np.int64)
        Q = sp.coo_matrix((2.0 * weights, (q_diag, q_diag)),
                          shape=(variable_count, variable_count)).tocsc()
        c = np.zeros(variable_count, dtype=np.float64)
        costs = np.asarray(data["edge_cost"], dtype=np.float64)
        c[:x_count] = np.fromiter(
            (costs[e, t] for e, _q, t in x_keys), dtype=np.float64, count=x_count)
        c[X_start:y_start] = -2.0 * weights * demand

        lower = np.zeros(variable_count, dtype=np.float64)
        upper = np.full(variable_count, np.inf, dtype=np.float64)
        upper[X_start:y_start] = demand
        meta = {"x_keys": x_keys, "y_keys": y_keys, "x_count": x_count,
                "q_count": q_count, "y_count": y_count, "x_start": x_start,
                "X_start": X_start, "y_start": y_start,
                "variable_count": variable_count, "equality_count": equality_count}
        return Q, c, A, b, G, h, lower, upper, meta

    @staticmethod
    def _objective(data: dict, x_keys, x: np.ndarray, X: np.ndarray) -> float:
        costs = np.asarray(data["edge_cost"], dtype=np.float64)
        edge_costs = np.fromiter((costs[e, t] for e, _q, t in x_keys),
                                 dtype=np.float64, count=len(x_keys))
        return float(np.dot(data["unmet_weight"],
                            (X - data["batch_demand"]) ** 2) + np.dot(edge_costs, x))

    @classmethod
    def metrics(cls, data: dict, result: dict) -> dict:
        """Recompute the original objective and primal constraint violations."""
        x, X, y = result["x"], result["X"], result["y"]
        x_keys, y_keys = result["x_keys"], result["y_keys"]
        m, horizon = len(data["edge_src"]), int(data["horizon"])
        balance = {}
        occupancy = np.zeros((m, horizon), dtype=np.float64)
        for value, (e, q, t) in zip(x, x_keys):
            tau = int(data["travel_time"][e, data["batch_commodity"][q]])
            src_state = (q, t, int(data["edge_src"][e]))
            dst_state = (q, t + tau, int(data["edge_dst"][e]))
            balance[src_state] = balance.get(src_state, 0.0) - value
            balance[dst_state] = balance.get(dst_state, 0.0) + value
            occupancy[e, t:t + tau] += value
        for q in range(len(X)):
            key = (q, int(data["release_time"][q]), int(data["batch_src"][q]))
            balance[key] = balance.get(key, 0.0) + X[q]
        delivered = np.zeros(len(X), dtype=np.float64)
        for value, (q, t) in zip(y, y_keys):
            key = (q, t, int(data["batch_dst"][q]))
            balance[key] = balance.get(key, 0.0) - value
            delivered[q] += value
        return {
            "objective": cls._objective(data, x_keys, x, X),
            "balance_max": max((abs(v) for v in balance.values()), default=0.0),
            "capacity_violation_max": float(np.maximum(
                occupancy - np.asarray(data["edge_capacity"]), 0.0).max(initial=0.0)),
            "delivery_identity_max": float(np.abs(delivered - X).max(initial=0.0)),
            "bounds_violation_max": float(max(
                np.maximum(-x, 0.0).max(initial=0.0),
                np.maximum(-y, 0.0).max(initial=0.0),
                np.maximum(-X, 0.0).max(initial=0.0),
                np.maximum(X - np.asarray(data["batch_demand"]), 0.0).max(initial=0.0))),
        }

    def solve(self, data: dict) -> dict:
        """Assemble and solve a problem with MPAX on the active JAX device."""
        import jax
        from mpax import create_qp

        jax.config.update("jax_enable_x64", True)
        Q, c, A, b, G, h, lower, upper, meta = self.build_qp(data)
        print("MPAX QP: "
              f"variables={meta['variable_count']:,} x={meta['x_count']:,} "
              f"X={meta['q_count']:,} y={meta['y_count']:,} "
              f"balance_rows={meta['equality_count']:,} "
              f"capacity_rows={G.shape[0]:,} nnz={A.nnz + G.nnz:,}", flush=True)
        qp = create_qp(Q, c, A, b, G, h, lower, upper, use_sparse_matrix=True)
        solver = checked_ra_pdhg()(
            eps_abs=self.eps_abs, eps_rel=self.eps_rel,
            iteration_limit=self.iteration_limit, verbose=self.verbose,
            jit=self.jit, unroll=not self.jit, warm_start=False)
        started = perf_counter()
        result = solver.optimize(qp)
        runtime = perf_counter() - started
        solution = np.asarray(result.primal_solution, dtype=np.float64)
        if solution.size != meta["variable_count"]:
            raise RuntimeError(f"MPAX returned {solution.size} primal entries; "
                               f"expected {meta['variable_count']}")
        x0, X0, y0 = meta["x_start"], meta["X_start"], meta["y_start"]
        x_count, q_count = meta["x_count"], meta["q_count"]
        output = {
            "x": solution[x0:x0 + x_count],
            "X": solution[X0:X0 + q_count],
            "y": solution[y0:],
            "x_keys": meta["x_keys"],
            "y_keys": meta["y_keys"],
            "runtime": runtime,
            "solver_result": result,
            "qp_meta": meta,
        }
        output["objective"] = self._objective(data, output["x_keys"],
                                              output["x"], output["X"])
        return output

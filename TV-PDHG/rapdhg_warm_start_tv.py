"""Congestion-aware MWU-like warm start for TV-MCNF PDHG."""
from __future__ import annotations

import argparse
import importlib.util
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from rapdhg_cold_start_tv import DEFAULT_PWEIGHT_LOG_STEP, TVMCNFPDHG

WARM_INIT_MODES = ("original", "price-calibrated", "capacity-repaired")


class TVMCNFWarmStartPDHG(TVMCNFPDHG):
    """TV-MCNF PDHG initialized by congestion-aware time-expanded routing."""

    def __init__(self, dtype=torch.float64, device="cuda:0", batches=10,
                 capacity_price_scale=2.0, pweight_log_step=DEFAULT_PWEIGHT_LOG_STEP):
        super().__init__(dtype=dtype, device=device, pweight_log_step=pweight_log_step)
        if batches < 1:
            raise ValueError("batches must be positive")
        if not isfinite(capacity_price_scale) or capacity_price_scale < 0:
            raise ValueError("capacity_price_scale must be finite and nonnegative")
        self.warm_start_batches = int(batches)
        self.capacity_price_scale = float(capacity_price_scale)
        self.warm_start_info = {}

    def create_data_from_arrays(
        self, num_nodes, edge_src, edge_dst, edge_cost, edge_capacity,
        travel_time, batch_src, batch_dst, batch_demand, batch_commodity=None,
        release_time=None, deadline=None, unmet_weight=None, horizon=None,
        edge_cost_time=None,
    ):
        shape = super().create_data_from_arrays(
            num_nodes, edge_src, edge_dst, edge_cost, edge_capacity, travel_time,
            batch_src, batch_dst, batch_demand, batch_commodity, release_time,
            deadline, unmet_weight, horizon, edge_cost_time)
        costs = np.asarray(edge_cost if edge_cost_time is None else edge_cost_time)
        if costs.ndim == 1:
            costs = np.broadcast_to(costs[:, None], (self.M, self.H)).copy()
        else:
            if costs.shape == (self.H, self.M):
                costs = costs.T
            costs = costs[:, :self.H]
        if not np.isfinite(costs).all() or (costs < 0).any():
            raise ValueError("warm-start edge costs must be finite and nonnegative")
        positive_costs = costs[costs > 0]
        reference_cost = np.median(positive_costs) if positive_costs.size else 1.0
        self.slot_cost = self._tensor(np.where(costs > 0, costs, reference_cost).T.reshape(-1))
        return shape

    def _init_unreachable_duals(self, nu, times):
        """Classify batches and fill zero-delivery certificates using each APSP result."""
        import sys

        project_root = str(Path(__file__).resolve().parents[1])
        if project_root not in sys.path:
            sys.path.insert(0, project_root)
        from FlowShrink.shortest_paths_gpu import parallel_bellman_ford_gpu

        # The static routine's timing decorator prints and synchronizes per call.
        apsp = parallel_bellman_ford_gpu.__wrapped__
        profiles, profile_id = np.unique(
            self.tau.T.cpu().numpy(), axis=0, return_inverse=True)
        src, dst = self.edge_src.cpu().numpy(), self.edge_dst.cpu().numpy()
        windows = self.deadline - self.release
        threshold = 2 * self.W * self.d
        fastest = torch.empty(self.Q, device=self.device, dtype=torch.float64)
        for profile, travel in enumerate(profiles):
            # Retain zero-capacity arcs for closure on all model flow variables.
            weights = np.full((self.N, self.N), np.inf)
            np.minimum.at(weights, (src, dst), travel)
            distances, _, _ = apsp(
                self._tensor(weights, torch.float64), device=self.device, dtype=torch.float64)
            q = self._tensor(np.flatnonzero(profile_id == profile), torch.long)
            travel_times = distances[self.batch_src[q], self.batch_dst[q]]
            fastest[q] = travel_times
            unreachable = q[travel_times > windows[q]]

            elapsed = times - self.release[unreachable, None]
            in_window = (elapsed >= 0) & (times <= self.deadline[unreachable, None])
            from_source = distances[self.batch_src[unreachable]]
            envelope = in_window[..., None] & (from_source[:, None, :] <= elapsed[..., None])
            nu[unreachable] = torch.where(envelope, threshold[unreachable, None, None], 0.0)
            del distances
        return fastest <= windows, torch.isinf(fastest)

    def _routing_edges(self, active):
        """Group admissible compressed flow indices by departure time."""
        zero_slots = (self.c.view(self.H, self.M) == 0).cumsum(dim=0)
        prefix = torch.nn.functional.pad(zero_slots, (0, 0, 1, 0))
        positive_capacity = (
            prefix[self.x_end_time, self.x_e] == prefix[self.x_t, self.x_e])
        ids = torch.where(positive_capacity & active[self.x_q])[0]
        departure = self.x_t[ids]
        ordered = ids[departure.argsort()]
        counts = torch.bincount(departure, minlength=self.H).tolist()
        return ordered, ordered.split(counts)

    def _time_potentials(self, edge_cost, edges_by_slot):
        """Compute minimum cost to a delivery state by reverse time relaxation."""
        potential = torch.full_like(self._balance_buffer, float("inf"))
        potential[self.y_state] = 0
        for edges in reversed(edges_by_slot):
            if edges.numel():
                candidate = edge_cost[edges] + potential[self.x_dst_state[edges]]
                potential.scatter_reduce_(
                    0, self.x_src_state[edges], candidate, reduce="amin")
        return potential

    def _route_round(self, x, y, potential, edge_cost, edges, amount, max_hops):
        """Trace minimum cost paths and add one demand fraction per batch."""
        src = self.x_src_state[edges]
        candidate = edge_cost[edges] + potential[self.x_dst_state[edges]]
        tight = torch.isfinite(candidate) & (candidate == potential[src])
        next_edge = torch.full_like(potential, self.I, dtype=torch.long)
        next_edge.scatter_reduce_(
            0, src, torch.where(tight, edges, self.I), reduce="amin")

        state = self.source_state
        state_size = (self.H + 1) * self.N
        for _ in range(max_hops):
            edge = next_edge[state]
            # Already delivered batches stay at their first destination state.
            move = (state % self.N != self.batch_dst) & (edge < self.I) & (amount > 0)
            edge = edge.clamp_max(self.I - 1)
            x.index_add_(0, edge, torch.where(move, amount, 0.0))
            state = torch.where(move, self.x_dst_state[edge], state)

        delivered = torch.where(state % self.N == self.batch_dst, amount, 0.0)
        arrival = (state % state_size) // self.N
        widths = self.deadline - self.release + 1
        y_index = widths.cumsum(0) - widths + arrival - self.release
        y.index_add_(0, y_index, delivered)
        return delivered

    def _capacity_repair_scale(self, x):
        """Per-batch minimum c/load across all occupied slots of its routes."""
        load = self._capacity(x)
        ratio = torch.where(load > self.c, self.c / load, 1.0)
        scale = torch.ones_like(self.d)
        used = x.nonzero(as_tuple=True)[0]
        if used.numel():
            t, e = self.x_t[used], self.x_e[used]
            duration = self.x_tau[used]
            limit = torch.ones_like(x[used])
            for offset in range(int(duration.max().item())):
                slot = (t + offset).clamp_max(self.H - 1)
                limit = limit.minimum(torch.where(offset < duration, ratio[slot * self.M + e], 1.0))
            scale.scatter_reduce_(0, self.x_q[used], limit, reduce="amin")
        return scale

    @torch.no_grad()
    def make_initials(self, mode="original"):
        """Construct x, X, y and the flow balance and capacity multipliers."""
        if not self._ready:
            raise RuntimeError("call create_data_from_arrays first")
        if mode not in WARM_INIT_MODES:
            raise ValueError(f"unknown warm initialization: {mode}")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = perf_counter()

        x, X, y, nu, price = super().make_initials()
        nu = nu.view(self.Q, self.H + 1, self.N)
        times = torch.arange(self.H + 1, device=self.device)
        active, disconnected = self._init_unreachable_duals(nu, times)
        edges, by_slot = self._routing_edges(active)
        max_hops = int((self.deadline - self.release).max().item())
        positive = self.c > 0
        denominator = torch.where(positive, self.c, 1.0)
        routed = torch.zeros_like(self.release)

        for batch in range(self.warm_start_batches):
            edge_cost = self.p + self._capacity_transpose(price)
            potential = self._time_potentials(edge_cost, by_slot)
            if batch == 0:
                route_cost = potential[self.source_state]
                target = (self.d - route_cost / (2 * self.W)).clamp_min(0)
            # Use differences of cumulative targets to keep the total at target.
            amount = (target * ((batch + 1) / self.warm_start_batches)
                      - target * (batch / self.warm_start_batches))
            delivered = self._route_round(
                x, y, potential, edge_cost, edges, amount, max_hops)
            X += delivered
            routed += delivered > 0

            load = self._capacity(x)
            overload = torch.where(positive, (load - self.c).clamp_min(0), 0.0)
            price = self.capacity_price_scale * self.slot_cost * (overload / denominator)

        potential = self._time_potentials(
            self.p + self._capacity_transpose(price), by_slot)
        original_delivery = X.sum()
        if mode != "original":
            # Only reduce deliveries, keeping the routed mix and conservation.
            target_final = (self.d - potential[self.source_state] / (2 * self.W)).clamp_min(0)
            scale = torch.where(X > 0, target_final / X, 1.0).clamp_max(1)
            x.mul_(scale[self.x_q])
            X.mul_(scale)
            y.mul_(scale[self.y_q])
        calibrated_delivery = X.sum()
        if mode == "capacity-repaired":
            scale = self._capacity_repair_scale(x)
            x.mul_(scale[self.x_q])
            X.mul_(scale)
            y.mul_(scale[self.y_q])
        if mode != "original":
            load = self._capacity(x)
        # A zero potential on a dead end can make an incoming arc look cheap.
        # The largest finite potential of the batch preserves nonnegative
        # reduced costs on the routing graph.
        potential = potential.view(self.Q, self.H + 1, self.N)
        finite = torch.isfinite(potential)
        max_finite = torch.where(finite, potential, 0.0).amax(dim=(1, 2), keepdim=True)
        in_window = ((times >= self.release[:, None]) & (times <= self.deadline[:, None]))
        routing_nu = torch.where(
            finite, potential, torch.where(in_window[..., None], max_finite, 0.0))
        torch.where(active[:, None, None], routing_nu, nu, out=nu)
        diagnostics = torch.stack((
            active.sum(), (routed > 0).sum(), routed.sum(), X.sum(),
            (load - self.c).clamp_min(0).max(), price.max(),
            disconnected.sum(), (~active & ~disconnected).sum(),
            original_delivery, calibrated_delivery, (X > 0).sum(),
        )).tolist()
        self.warm_start_info = {
            "initialization_mode": mode,
            "initialization_time_s": perf_counter() - started,
            "batches": self.warm_start_batches,
            "deadline_feasible_batches": int(diagnostics[0]),
            "routed_batches": int(diagnostics[1]),
            "routed_batch_rounds": int(diagnostics[2]),
            "delivered_flow": diagnostics[3],
            "capacity_price_scale": self.capacity_price_scale,
            "initial_capacity_violation": diagnostics[4],
            "initial_capacity_price_max": diagnostics[5],
            "topologically_unreachable_batches": int(diagnostics[6]),
            "deadline_exceeded_batches": int(diagnostics[7]),
            "original_routed_flow": diagnostics[8],
            "price_calibrated_flow": diagnostics[9],
            "positive_dispatch_batches": int(diagnostics[10]),
        }
        return x, X, y, nu.flatten(), price


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--problem", type=Path, required=True,
                        help="NPZ problem produced by abilene_problem.py")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--warm-start-batches", type=int, default=10,
                        help="number of congestion-price routing rounds")
    parser.add_argument("--capacity-price-scale", type=float, default=2.0,
                        help="scale for overload-based capacity shadow prices")
    parser.add_argument("--warm-init", choices=WARM_INIT_MODES, default="original",
                        help="optionally scale routed flows using final prices and capacity")
    parser.add_argument("--max-iter", type=int, default=100000)
    parser.add_argument("--tol", type=float, default=1e-2)
    parser.add_argument("--check-interval", type=int, default=100)
    parser.add_argument("--eta", type=float, default=0.95)
    parser.add_argument("--pweight-log-step", type=float, default=DEFAULT_PWEIGHT_LOG_STEP,
                        help="log(pweight) step for normalized balancing (0 disables adaptation)")
    parser.add_argument("--verbose", action="store_true",
                        help="print iteration progress at each residual check")
    parser.add_argument("--no-compile", action="store_true",
                        help="run the PDHG step without torch.compile")
    args = parser.parse_args(argv)
    if (args.warm_start_batches < 1 or not isfinite(args.capacity_price_scale)
            or args.capacity_price_scale < 0):
        parser.error("warm-start batches must be positive and price scale finite and nonnegative")
    if args.max_iter < 1 or args.check_interval < 1 or args.tol <= 0 or args.eta <= 0:
        parser.error("max-iter, check-interval, tol and eta must be positive")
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
    solver = TVMCNFWarmStartPDHG(
        dtype=dtype, device=args.device, batches=args.warm_start_batches,
        capacity_price_scale=args.capacity_price_scale, pweight_log_step=args.pweight_log_step)
    solver.create_data_from_problem(data)
    print(f"Problem={args.problem} factor={metadata.get('factor')} seed={metadata.get('seed')} "
          f"N={data['num_nodes']} M={len(data['edge_src'])} "
          f"Q={len(data['batch_demand'])} H={data['horizon']} "
          f"dtype={args.dtype} device={args.device} warm_start_batches={args.warm_start_batches} "
          f"pweight_balance=normalized pweight_log_step={args.pweight_log_step}",
          flush=args.verbose)
    if not args.no_compile:
        solver.pdhg_step_fn = torch.compile(solver.pdhg_step_fn, dynamic=True)
    initials = solver.make_initials(args.warm_init)
    print("Warm start: " + " ".join(
        f"{key}={value}" for key, value in solver.warm_start_info.items()), flush=args.verbose)
    _, X, _, _, _, info = solver.pdhg_solve(
        initials=initials, max_iter=args.max_iter, tol=args.tol,
        check_interval=args.check_interval, eta=args.eta, verbose=args.verbose)
    delivered = X.sum().item()
    total = solver.d.sum().item()
    print(f"objective={info['objective']:.12g} delivered={delivered:.8g}/{total:.8g} "
          f"delivery_rate={delivered/max(total, 1e-30):.6f} "
          f"iterations={info['iterations']} converged={info['converged']} "
          f"primal_residual={info['primal']:.3e} dual_residual={info['dual']:.3e} "
          f"capacity_violation_max={info['capacity_violation']:.3e}")
    print(f"solver_time_s={info['solver_time_s']:.6f} "
          f"end_to_end_time_s={perf_counter()-started:.6f}")


if __name__ == "__main__":
    main()


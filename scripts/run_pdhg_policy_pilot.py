"""Run TV-PDHG policy ablations with MPAX-style stopping and per-point diagnostics."""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "TV-PDHG"))
from abilene_problem import load_problem
from rapdhg_cold_start_tv import TVMCNFPDHG
from rapdhg_warm_start_tv import TVMCNFWarmStartPDHG
from pilot_policy import Policy, _sync, pilot_solve

POLICIES = {
    "legacy": Policy(),
    "normalized": Policy("normalized"),
    "normalized_warm": Policy("normalized"),
    "epoch": Policy("raw", "epoch", True, "current"),
    "distance_epoch": Policy("distance", "epoch", True, "average"),
    "distance_epoch_warm": Policy("distance", "epoch", True, "average"),
    "legacy_warm": Policy(),
    "normalized_epoch": Policy("normalized", "epoch", True, "either"),
    "normalized_epoch_warm": Policy("normalized", "epoch", True, "either"),
}

EPS_ABS, EPS_REL = 1e-2, 1e-7
FIELDS = ("policy problem device max_iter interval eps_abs eps_rel compiled converged iterations "
          "solver_s build_s compile_s init_s repeated_e2e_s first_e2e_s peak_run_mib selected weight "
          "resets restarts weight_updates rp_inf rd_inf gap_abs rp_rel rd_rel gap_rel balance_max "
          "capacity_max identity_max objective").split()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--problem", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-iter", type=int, default=30000)
    ap.add_argument("--interval", type=int, default=100)
    ap.add_argument("--policies", nargs="+", choices=POLICIES,
                    default=["legacy", "normalized", "epoch", "distance_epoch",
                             "normalized_warm", "distance_epoch_warm"])
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()
    if min(args.max_iter, args.interval) < 1:
        ap.error("--max-iter and --interval must be positive")
    if not args.no_compile:
        torch._dynamo.config.cache_size_limit = 32
    data = load_problem(args.problem)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    is_cuda = args.device.startswith("cuda")
    with (args.output.open("w", newline="") as summary,
          args.output.with_suffix(".jsonl").open("w") as traces):
        writer = csv.DictWriter(summary, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for name in args.policies:
            policy = POLICIES[name]
            warm = name.endswith("_warm")
            print(f"START {name} {policy}", flush=True)
            if warm not in cache:
                began = perf_counter()
                cls = TVMCNFWarmStartPDHG if warm else TVMCNFPDHG
                solver = cls(dtype=torch.float64, device=args.device)
                solver.create_data_from_problem(data)
                _sync(solver)
                build_s = perf_counter() - began
                compile_s = 0.
                if not args.no_compile:
                    proto = TVMCNFPDHG.make_initials(solver)
                    scalar = torch.tensor(.95, device=solver.device, dtype=solver.dtype)
                    theta = torch.ones_like(scalar)
                    _sync(solver)
                    began = perf_counter()
                    solver.pdhg_step_fn = torch.compile(solver.pdhg_step_fn, dynamic=True)
                    with torch.no_grad():
                        # Compile the initial/reset and ordinary step signatures
                        # and both scalar layouts before the timed loop.
                        separate = tuple(v.clone() for v in proto[:3])
                        for extrap in (proto[:3], separate):
                            for tau in (scalar, scalar.clone()):
                                solver.pdhg_step_fn(*proto, *extrap, scalar, tau, theta)
                    _sync(solver)
                    compile_s = perf_counter() - began
                    del proto, separate, extrap
                cache[warm] = solver, build_s, compile_s
            solver, build_s, compile_s = cache[warm]
            if is_cuda:
                torch.cuda.reset_peak_memory_stats(solver.device)
                base_memory = torch.cuda.memory_allocated(solver.device)
            began = perf_counter()
            initial = solver.make_initials()
            _sync(solver)
            init_s = perf_counter() - began

            def progress(record):
                point = record["current"]
                avg = record.get("average", {})
                print(f"{name} iter={record['iteration']} "
                      f"cur={point['rp_rel']:.2e}/{point['rd_rel']:.2e}/{point['gap_rel']:.2e} "
                      f"avg={avg.get('rp_rel', float('nan')):.2e}/{avg.get('rd_rel', float('nan')):.2e}/"
                      f"{avg.get('gap_rel', float('nan')):.2e} "
                      f"cap={point['capacity_max']:.2e} w={record['weight']:.2f} "
                      f"rst={record['resets']}/{record['restarts']}", flush=True)

            result, trace = pilot_solve(
                solver, policy, initial, max_iter=args.max_iter, interval=args.interval,
                eps_abs=EPS_ABS, eps_rel=EPS_REL, progress=progress)
            peak = ((torch.cuda.max_memory_allocated(solver.device) - base_memory) / 2**20
                    if is_cuda else None)
            repeated_e2e = build_s + init_s + result["solver_s"]
            row = dict(policy=name, problem=str(args.problem), device=args.device,
                       max_iter=args.max_iter, interval=args.interval, eps_abs=EPS_ABS,
                       eps_rel=EPS_REL, compiled=not args.no_compile, build_s=build_s,
                       compile_s=compile_s, init_s=init_s, repeated_e2e_s=repeated_e2e,
                       first_e2e_s=repeated_e2e+compile_s, peak_run_mib=peak, **result)
            writer.writerow(row)
            summary.flush()
            for record in trace:
                traces.write(json.dumps(dict(policy=name, **record)) + "\n")
            traces.flush()
            print("RESULT", json.dumps(row), flush=True)
            del initial


if __name__ == "__main__":
    main()

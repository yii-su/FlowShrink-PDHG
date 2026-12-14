"""Experimental policies for TV-PDHG. The production solve loop is unchanged."""
from dataclasses import dataclass
from time import perf_counter

import torch


@dataclass(frozen=True)
class Policy:
    weight: str = "raw"
    restart: str = "legacy"
    average: bool = False
    output: str = "current"


def _sync(model):
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)


def metrics(model, state, eps_abs, eps_rel, control=False):
    """MPAX's unscaled infinity-norm stopping test for this boxed QP.

    The gap uses the expanded QP objective without its constant, as in MPAX.
    State stays inside the simple bounds by projection and convex averaging.
    """
    x, X, y, nu, lam = state
    bal = model._balance(x, X, y)
    cap = model._capacity(x)
    cap_max = (cap - model.c).clamp_min(0).amax()
    bal_max = bal.abs().amax()
    rp = torch.maximum(bal_max, cap_max)
    kx = nu[model.x_dst_state] - nu[model.x_src_state] + model._capacity_transpose(lam)
    kX, ky = nu[model.source_state], -nu[model.y_state]
    qX = 2 * model.W * X
    cX = -2 * model.W * model.d
    gx, gX = model.p + kx, cX + qX + kX
    rd = torch.maximum(gx.clamp_max(0).abs().amax(), ky.clamp_max(0).abs().amax())
    rp_scale = torch.stack((model.c.amax(), cap.abs().amax(), bal_max)).amax()
    rd_scale = torch.stack((model.p.abs().amax(), cX.abs().amax(), qX.abs().amax(),
                            kx.abs().amax(), kX.abs().amax(), ky.abs().amax())).amax()
    quad = torch.dot(model.W, X.square())
    primal = torch.dot(model.p, x) + quad + torch.dot(cX, X)
    dual = -torch.dot(model.c, lam) - quad + torch.dot(model.d, gX.clamp_max(0))
    gap = (primal - dual).abs()
    gap_scale = torch.maximum(primal.abs(), dual.abs())
    offset = eps_abs / eps_rel
    delivered = torch.zeros_like(X).index_add_(0, model.y_q, y)
    result = {
        "rp_inf": rp, "rd_inf": rd, "gap_abs": gap,
        "rp_rel": rp / (offset + rp_scale),
        "rd_rel": rd / (offset + rd_scale),
        "gap_rel": gap / (offset + gap_scale),
        "balance_max": bal_max, "capacity_max": cap_max,
        "identity_max": (X - delivered).abs().amax(),
        "objective": primal + torch.dot(model.W, model.d.square()),
    }
    if control:
        # Projected stationarity also detects complementarity at the box bounds.
        sx = torch.minimum(gx, x / model.tx0)
        sX = gX.maximum((X - model.d) / model.tX0).minimum(X / model.tX0)
        sy = torch.minimum(ky, y / model.ty0)
        result["control_p"] = rp / (1 + rp_scale)
        result["control_d"] = torch.stack(
            (sx.abs().amax(), sX.abs().amax(), sy.abs().amax())).amax() / (1 + rd_scale)
        result["control_gap"] = gap / (1 + gap_scale)
    return result


def _distance_ratio(model, average, anchor):
    # Euclidean distances in coordinates induced by the fixed diagonal
    # preconditioners, with neither pweight nor eta folded into the metric.
    base = model.tx0, model.tX0, model.ty0, model.snu0, model.slam0
    sq = [(a - b).square().div_(d).sum() for a, b, d in zip(average, anchor, base)]
    dp = (sq[0] + sq[1] + sq[2]).sqrt()
    dd = (sq[3] + sq[4]).sqrt()
    return dp, dd


def _legacy_score(model, state, previous, tau):
    x, X, y, nu, lam = state
    px, pX, py, pnu, plam = previous
    bal = model._balance(x, X, y)
    vio = (model._capacity(x) - model.c).clamp_min(0)
    dn = nu - pnu
    dx = ((x - px) / (tau * model.tx0) + dn[model.x_dst_state]
          - dn[model.x_src_state] + model._capacity_transpose(lam - plam))
    dX = (X - pX) / (tau * model.tX0) + dn[model.source_state]
    dy = (y - py) / (tau * model.ty0) - dn[model.y_state]
    return (torch.dot(bal, bal) + torch.dot(vio, vio)).sqrt(), (
        torch.dot(dx, dx) + torch.dot(dX, dX) + torch.dot(dy, dy)).sqrt()


def _host(metrics_by_point):
    flat = {(p, k): v for p, values in metrics_by_point.items() for k, v in values.items()}
    host = torch.stack(tuple(flat.values())).tolist()
    return {p: {k: v for (point, k), v in zip(flat, host) if p == point}
            for p in metrics_by_point}


def _merit(m):
    return max(m["control_p"], m["control_d"], m["control_gap"])


@torch.no_grad()
def pilot_solve(model, policy, initial, *, max_iter, interval, eps_abs, eps_rel,
                eta=0.95, distance_period=512, progress=None):
    _sync(model)
    started = perf_counter()
    z = initial
    extrap = z[:3]
    scalar = torch.tensor(eta, device=model.device, dtype=model.dtype)
    theta = torch.ones_like(scalar)
    weight, tau, sigma = 1.0, scalar, scalar
    average = None
    anchor = z
    count, score_at_anchor, last_ratio = 0, None, 1.0
    best_raw = float("inf")
    resets, restarts, updates = 0, 0, 0
    checks = []
    control = policy.weight == "normalized" or policy.restart == "epoch"
    averaging = policy.average or policy.weight == "distance" or policy.restart == "epoch"
    stop = False
    for i in range(1, max_iter + 1):
        next_step = model.pdhg_step_fn(*z, *extrap, sigma, tau, theta)
        previous, z, extrap = z, next_step[:5], next_step[5:]
        count += 1
        if averaging:
            if average is None:
                average = tuple(v.clone() for v in z)
            else:
                # eta is fixed; step-size weighting therefore gives equal weights.
                torch._foreach_lerp_(average, z, 1 / count)
        if i != 1 and (i - 1) % interval != 0 and i != max_iter:
            continue
        values = {"current": metrics(model, z, eps_abs, eps_rel, control)}
        if average is not None:
            values["average"] = metrics(model, average, eps_abs, eps_rel, control)
        rp, rd = _legacy_score(model, z, previous, tau)
        values["current"].update(raw_rp_l2=rp, raw_rd_l2=rd)
        vals = _host(values)
        cur = vals["current"]
        raw = max(cur["raw_rp_l2"], cur["raw_rd_l2"])
        selected = (min(vals, key=lambda key: max(vals[key][m] for m in
                    ("rp_rel", "rd_rel", "gap_rel"))) if policy.output == "either"
                    else policy.output)
        picked = vals[selected]

        def passes(m):
            return max(m["rp_rel"], m["rd_rel"], m["gap_rel"]) < eps_rel

        record = dict(iteration=i, time_s=perf_counter()-started, weight=weight,
                      resets=resets, restarts=restarts, weight_updates=updates,
                      **vals)
        checks.append(record)
        if progress and (i == 1 or (i - 1) % (50 * interval) == 0 or i == max_iter or passes(picked)):
            progress(record)
        if passes(picked):
            stop = True
            break
        if i == max_iter:
            break

        restarted = False
        if policy.restart == "legacy":
            if raw > best_raw * 1.05:
                extrap = z[:3]
                resets += 1
            best_raw = min(raw, best_raw)
        elif policy.restart == "epoch":
            candidate = min(vals, key=lambda p: _merit(vals[p]))
            score = _merit(vals[candidate])
            if score_at_anchor is None:
                score_at_anchor = _merit(cur)
            ratio = score / max(score_at_anchor, 1e-30)
            # Compare to the current epoch anchor, and track the previous
            # checked ratio. Force a restart if the epoch grows too long.
            restarted = i > 1 and (
                (ratio < .8 and (ratio < .2 or ratio > last_ratio))
                or count >= max(4 * interval, .36 * i))
            last_ratio = ratio
            if restarted:
                z = average if candidate == "average" else z
                extrap = z[:3]
                score_at_anchor = score
                last_ratio = 1.0
                restarts += 1

        old_weight = weight
        if policy.weight == "distance":
            if restarted or (policy.restart != "epoch" and count >= distance_period):
                dp, dd = torch.stack(_distance_ratio(model, average, anchor)).tolist()
                if min(dp, dd) > 1e-12:
                    # Clip the target to the same range as the legacy weight.
                    target = min(max(dd / dp, 1e-5), 1e5)
                    weight = weight**.8 * target**.2
                anchor = z
                average, count = None, 0
        else:
            if policy.weight == "normalized":
                ratio = cur["control_p"] / max(cur["control_d"], 1e-12)
            else:
                ratio = cur["raw_rp_l2"] / max(cur["raw_rd_l2"], 1e-12)
            if ratio > 1.25 or ratio < .8:
                weight *= 1.0512710963760241 if ratio > 1.25 else .951229424500714
                weight = min(max(weight, 1e-5), 1e5)
        if weight != old_weight:
            updates += 1
            tau, sigma = scalar / weight, scalar * weight
        if restarted:
            anchor = z
            average, count = None, 0
    _sync(model)
    elapsed = perf_counter() - started
    return dict(converged=stop, iterations=i, solver_s=elapsed, selected=selected,
                weight=weight, resets=resets, restarts=restarts, weight_updates=updates,
                **checks[-1][selected]), checks

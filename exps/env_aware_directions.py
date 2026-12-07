"""Which extensions of the (GPU clock, speed) problem pay off, per environment (model-based, no new measurements).

Same models as exps/env_aware_analysis.py (measured Jetson tables at CPU 576 MHz, p95 latency, DARO drive model,
braking rule v (L + t_act) + v^2/2a + margin <= D_safe). One VLM request per decision segment of length D,
triggered so that the answer is in before the decision point.

Variants (each solved exactly over F_GPU x speed grids):
    const       constant speed over the segment, board idles at the request clock     (= methods.problem, J*)
    +idle306    as const, but the board idles at the lowest GPU clock between requests (separate idle clock)
    +profile    two-phase speed: cruise v_c on the free stretch, inference speed v_i only while the request runs
                (distance v_i L); v_i = 0 is stop-and-think. Speed changes cost the DARO ramp energy
                (2 ramp_extra(v_i, v_c)) and v_c - v_i / a of extra time at the lower speed (conservative).
    +both       +profile and +idle306
    race        f = max, v = largest safe constant speed (environment-unaware reference)

  python exps/env_aware_directions.py  -> results/env_aware_directions.csv (+ printed summary)

Finding (2026-12-05): the gains of +profile / +idle306 are gaps of the segment model (methods.problem /
methods.enve.solve: fixed segment per request; until the fix of 2026-12-05 also feasibility before energy, one
clock for request and idle and no one-request-per-segment rule; EnVE / Oracle now plan stops by energy and idle
at the lowest-power clock). The
task-level framework used by the closed-loop simulator (methods.tasks / methods.task_policies) already has the
idle down-clock (two_clock), the trigger choice and stop-and-look. A slow-look mode (look at 0 < v_i < v_c) was
tried there and dropped: its optimum always sits at v_i = v_c (smooth) or v_i -> 0 (stop-and-look), because the
distance a request's answer must cover grows with v_i L and the request energy is shared by less progress.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exps.env_aware_analysis import CPU, D_SAFE, D_SEG, VLMS, WORK  # noqa: E402
from exps.eval_tasks import _load  # noqa: E402
from methods.enve import solve  # noqa: E402
from methods.problem import Event, Robot  # noqa: E402
from utils.paths import RESULTS  # noqa: E402

VC = np.round(np.arange(0.5, 3.0001, 0.05), 3)


def profile_J(rb, D, Ds, L, E, p_run, p_gap, mode="profile"):
    """Best segment energy [J/m] for one clock under one accounting; returns (J, v_c, v_i).
    mode: const (v_i = v_c <= cap), stopconst (const or stop-and-think v_i = 0), profile (any v_i <= cap)."""
    m = rb.motor
    cap = rb.v_cap(L, Ds)
    vis = [0.0] + [v for v in VC if v <= min(cap, rb.v_max)]
    best = (np.inf, None, None)
    Pc = m.p(VC)
    for vi in vis:
        s_i = vi * L
        if s_i > D:
            continue
        # ramp: decelerate v_c -> v_i before the trigger, accelerate back after; extra time at the slower speed
        e_ramp = 2 * np.array([float(m.ramp_extra(vi, vc)) for vc in VC])
        t_ramp = 2 * (VC - vi) / rb.a * 0.5          # time lost vs cruising: half the ramp duration per change
        t_cr = (D - s_i) / VC
        T = t_cr + L + t_ramp
        J = (E + p_gap * (T - L) + Pc * t_cr + float(m.p(vi)) * L + e_ramp) / D
        if mode != "profile":
            ok = (VC == vi) if vi > 0 else np.full(len(VC), mode == "stopconst")
            J = np.where(ok, J, np.inf)
        k = int(np.argmin(J))
        if J[k] < best[0]:
            best = (float(J[k]), float(VC[k]), vi)
    return best


def main():
    rb = Robot(constraint="braking")
    rows = []
    for vk, vname in VLMS.items():
        _, prof = _load(vk, CPU, 0.95)
        gpus, fmin, fmax = prof.gpus, min(prof.gpus), max(prof.gpus)
        p_lo = prof.p_idle[fmin]
        for wk, (inp, n) in WORK.items():
            n_vis, n_txt = (int(x) for x in prof.inputs.loc[inp])
            LE = {f: (prof.L(f, inp, n), prof.E(f, inp, n)) for f in gpus}
            for D in D_SEG:
                for Ds in D_SAFE:
                    ev = Event(inp, n_vis, n_txt, n, Ds, D)
                    r = dict(vlm=vname, work=wk, D=D, D_safe=Ds)
                    f, v, J, ok = solve(ev, gpus, lambda g: LE[g], prof.p_idle, rb)
                    r.update(J_const=J, f_const=f, v_const=v, ok_const=ok)
                    pid = {g: p_lo for g in gpus}
                    f2, v2, J2, _ = solve(ev, gpus, lambda g: LE[g], pid, rb)
                    r.update(J_idle306=J2, f_idle306=f2)
                    # race: f max, largest safe constant speed (stops if even v_min is unsafe)
                    L, E = LE[fmax]
                    vr = max(min(rb.v_max, rb.v_cap(L, Ds, D)), rb.v_min)
                    r["J_race"] = rb.J(L, E, prof.p_idle[fmax], vr, ev)
                    for tag, pg, mode in (("c", None, "const"), ("sc", None, "stopconst"), ("profile", None, "profile"),
                                          ("both", p_lo, "profile"), ("sc_idle306", p_lo, "stopconst")):
                        best = (np.inf, np.nan, np.nan, np.nan)
                        for g in gpus:
                            L, E = LE[g]
                            res = profile_J(rb, D, Ds, L, E, prof.p_idle[g], pg if pg is not None else prof.p_idle[g],
                                            mode)
                            if res[0] < best[0]:
                                best = res + (g,)
                        r.update({f"J_{tag}": best[0], f"vc_{tag}": best[1], f"vi_{tag}": best[2],
                                  f"f_{tag}": best[3]})
                    rows.append(r)
    S = pd.DataFrame(rows)
    # reference: best of constant speed and stop-and-think, same accounting (fixes the feasibility-first rule)
    S["J_ref"] = S.J_sc
    for k in ("const", "c", "sc_idle306", "profile", "both", "race"):
        S[f"d_{k}_pct"] = 100 * (S[f"J_{k}"] / S.J_ref - 1)
    S.to_csv(RESULTS / "env_aware_directions.csv", index=False)
    pd.set_option("display.width", 250)
    S["Ds_bin"] = pd.cut(S.D_safe, [0, 2, 5, 10, 21], labels=["<2", "2-5", "5-10", "10-20"])
    g = S.groupby(["vlm", "D", "Ds_bin"], observed=True)[[f"d_{k}_pct" for k in ("c", "race", "sc_idle306", "profile",
                                                                                  "both")]].median()
    print(g.round(1).to_string())
    print()
    d = S[(S.work == "448 reason") & (S.D == 10.0) & (S.vlm == "Qwen2.5-VL-3B")]
    print(d[["D_safe", "f_const", "v_const", "J_const", "J_c", "f_sc", "vi_sc", "J_sc", "f_profile", "vc_profile", "vi_profile", "J_profile",
             "f_both", "J_both", "d_both_pct"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()

"""Joint baselines vs EnVE on the waypoint routes (env_hil/waypoints.py), trace-driven on the measured Jetson data.

Every decision junction of a route is one event of the segment model (methods.problem: D_safe, segment length D,
local v_max, measured input, n_act). Resolution knob: the junction sign is readable up to R(W) = h W / (2 tan(fov/2)
px) metres in a W-wide image, so each measured width W in {224, 336, 448, 672} gives its own event (input W x
n_img x n_txt of the junction's class, D_safe(W) = min(approach, dsafe_max, R(W)); env_hil.waypoints.candidates).
A higher resolution is read from farther (longer budget, higher safe speed) but its request is slower and dearer.
Resolution rules:
    class   the junction class's resolution (raised only if the sign is unreadable at dsafe_min; the earlier setup)
    read    smallest width that reads the sign over the whole approach (672 px if none)
    max     672 px
    opt     the width minimising the policy's own planned J (Max-Adaptive / EnVE: predicted; Oracle: measured)
Readability is a threshold (legibility_px): no accuracy model, a readable sign is read correctly.
Each policy picks (GPU clock, speed) per event; its choice is replayed on
every measured repetition of that (clock, input) (latency TTA(n_act), request energy) and averaged; the board
idles at the policy's idle clock (EnVE / Oracle: lowest-power clock; others: the request clock). Robot: braking
rule (env_hil/config.yaml policy.constraint), v in [0.5, 3.0] m/s capped by the site / slow zone, fixed-speed
baselines at 1 m/s. Energy: Jetson VDD_IN (measured) + DARO drive model (methods/loco.py, illustrative).

Policies: Gov-Fixed, Max-Fixed, Max-Adaptive (= EnVE's solver without DVFS), DVFS-Fixed, Decoupled
(methods.joint_baselines), EnVE-1Clk (EnVE with one clock for request and idle), EnVE (predicted latency / energy,
unseen workload), Oracle (measured), each with the resolution rules in POLICIES ("<policy> [<rule>]").
Stops per route: planned (the policy's own plan, with its planning latency, already stops at the boundary) and
late (the plan did not stop, the measured latency made it stop); expected counts over the repetitions.

  python env_hil/waypoints.py --n 10        # routes (once)
  python exps/eval_waypoints.py             -> results/waypoint_events.csv, results/waypoint_routes.csv,
                                               results/waypoint_summary.csv, paper/figs/waypoint_eval.pdf
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exps.eval_tasks import MODELS  # noqa: E402
from env_hil.waypoints import RES, candidates, load_spec  # noqa: E402
from methods.enve import EnVE, Oracle, Profile, solve  # noqa: E402
from methods.joint_baselines import BASELINES, MaxAdaptive  # noqa: E402
from methods.problem import Event, Robot  # noqa: E402
from utils.paths import PAPER, RESULTS  # noqa: E402
from utils.vlm_data import MEASURED, Safety, at_tokens, load  # noqa: E402

ROUTES = Path(__file__).resolve().parents[1] / "env_hil" / "scenarios" / "waypoints"
VLMS = ("qwen25vl3b", "qwen3vl4b")
RULES = {"Gov-Fixed": ("class",), "Max-Fixed": ("class", "read", "max"), "Max-Adaptive": ("class", "read", "max", "opt"),
         "DVFS-Fixed": ("class",), "Decoupled": ("class", "read", "max"), "EnVE-1Clk": ("class", "opt"),
         "EnVE": ("class", "read", "max", "opt"), "Oracle": ("class", "opt")}
ORDER = [f"{p} [{r}]" for p, rs in RULES.items() for r in rs]
REF = "Max-Fixed [class]"


class EnVE1Clk(EnVE):
    name = "EnVE-1Clk"

    def __init__(self, prof, robot):
        super().__init__(prof, robot, two_clock=False)


def plan_L(pol, prof, f, ev):
    """Latency the policy plans with: EnVE's guarded prediction, else the profile's latency quantile."""
    if isinstance(pol, EnVE):
        return pol.predictor(ev.inp)(f, ev.n_vis, ev.n_txt, ev.n_act)[0] * (1 + pol.l_margin)
    return prof.L(f, ev.inp, ev.n_act)


def plan_J(pol, prof, robot, ev):
    """The policy's own planned J [J/m] for an event (resolution choice 'opt')."""
    if isinstance(pol, EnVE):
        P = pol.predictor(ev.inp)

        def LE(f):
            L, E = P(f, ev.n_vis, ev.n_txt, ev.n_act)
            return L * (1 + pol.l_margin), E
        return solve(ev, prof.gpus, LE, prof.p_idle, robot, f_idle=pol.idle_gpu)[2]
    meas = lambda f: (prof.L(f, ev.inp, ev.n_act), prof.E(f, ev.inp, ev.n_act))  # noqa: E731
    if isinstance(pol, Oracle):
        return solve(ev, prof.gpus, meas, prof.p_idle, robot, f_idle=pol.idle_gpu)[2]
    if isinstance(pol, MaxAdaptive):
        return solve(ev, [max(prof.gpus)], meas, prof.p_idle, robot)[2]
    raise ValueError(f"no planned J for {pol.name}")


def junction_events(e, prof, site, cam):
    """{rule-independent W: Event} for every measured width, plus the class event."""
    out = {}
    n_img, n_txt_t = int(e["n_img"]), int(e["n_txt"])
    for W, ds in candidates(e, site, cam).items():
        inp = f"{RES[W]} x{n_img} t{n_txt_t}"
        n_vis, n_txt = (int(x) for x in prof.inputs.loc[inp])
        out[W] = Event(inp, n_vis, n_txt, int(e["n_act"]), float(ds), float(e["D"]), float(e["v_max"]))
    n_vis, n_txt = (int(x) for x in prof.inputs.loc[e["inp"]])
    out["class"] = Event(e["inp"], n_vis, n_txt, int(e["n_act"]), float(e["D_safe"]), float(e["D"]), float(e["v_max"]))
    return out


def pick(rule, pol, prof, robot, evs, e, site):
    if rule == "class":
        return evs["class"]
    if rule == "max":
        return evs[672]
    if rule == "read":
        need = min(float(e["approach"]), float(site["dsafe"][1]))
        return next((evs[W] for W in sorted(RES) if evs[W].D_safe >= need - 1e-9), evs[672])
    return min((evs[W] for W in sorted(RES)), key=lambda ev: plan_J(pol, prof, robot, ev))


def run(vlm, routes, cpu, q, robot):
    raw, agg, _ = load(MODELS[vlm][1], Safety(q=q))
    prof = Profile(agg, cpu, MEASURED)
    spec = load_spec()
    pols = [B(prof, robot) for B in BASELINES] + [EnVE1Clk(prof, robot), EnVE(prof, robot), Oracle(prof, robot)]
    samples = {k: d for k, d in raw.groupby(["cpu", "gpu", "inp"])}
    rows = []
    for r in routes:
        site = spec["sites"][r["site"]]
        for k, e in enumerate(r["events"]):
            evs = junction_events(e, prof, site, spec["camera"])
            for pol, rule in ((p, ru) for p in pols for ru in RULES[p.name]):
                ev = pick(rule, pol, prof, robot, evs, e, site)
                (c, g), v = pol.decide(ev)
                gi = pol.idle_gpu if pol.idle_gpu is not None else g
                s = samples[(c, g, ev.inp)]
                L = [float(at_tokens(ev.n_act, list(x), MEASURED)) / 1000
                     for x in s[[f"tta_{m}" for m in MEASURED]].values]
                E = [float(at_tokens(ev.n_act, list(x), MEASURED)) for x in s[[f"energy_{m}" for m in MEASURED]].values]
                seg = pd.DataFrame([robot.segment(l_, e_, prof.p_idle[gi], v, ev) for l_, e_ in zip(L, E)]).mean()
                planned = robot.segment(plan_L(pol, prof, g, ev), 0.0, prof.p_idle[gi], v, ev)["stop"]
                rows.append(dict(vlm=MODELS[vlm][0], site=r["site"], route=r["name"], event=k, cls=e["cls"],
                                 inp=ev.inp, res=int(ev.inp.split("x")[0]), n_act=ev.n_act, D_safe=ev.D_safe, D=ev.D,
                                 v_max=ev.v_max, policy=f"{pol.name} [{rule}]", base_policy=pol.name, rule=rule, gpu=g, idle_gpu=gi, v=v, E=seg.J * ev.D,
                                 E_comp=seg.J_comp * ev.D, E_mech=seg.J_mech * ev.D, T=seg["T"],
                                 p_stop=seg.stop, planned_stop=bool(planned),
                                 late_stop=0.0 if planned else seg.stop))
    return pd.DataFrame(rows)


def figure(R, routes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sites = list(dict.fromkeys(R.site))
    fig, ax = plt.subplots(2, len(sites), figsize=(3.4 * len(sites), 9.5), gridspec_kw=dict(height_ratios=[1, 2.3]))
    for j, site in enumerate(sites):
        r = next(x for x in routes if x["site"] == site)
        P = np.array(r["waypoints"])
        a = ax[0, j]
        a.plot(P[:, 0], P[:, 1], "-", color="#888", lw=1.2)
        J = np.array([e["junction_xy"] for e in r["events"]])
        sc = a.scatter(J[:, 0], J[:, 1], c=[e["D_safe"] for e in r["events"]], cmap="viridis", s=28, zorder=3,
                       vmin=1.5, vmax=15)
        a.plot(*P[0], "k^", ms=6)
        a.plot(*P[-1], "ks", ms=6)
        a.set_aspect("equal")
        a.set_title(f"{r['name']} ({r['n_events']} decisions, {r['length']:.0f} m)", fontsize=8)
        a.tick_params(labelsize=7)
        if j == len(sites) - 1:
            cb = fig.colorbar(sc, ax=a, fraction=0.046)
            cb.set_label("D_safe [m]", fontsize=7)
            cb.ax.tick_params(labelsize=7)
        b = ax[1, j]
        d = R[R.site == site].groupby(["vlm", "policy"]).save_max.mean().unstack(0).reindex(ORDER)
        y = np.arange(len(ORDER))
        for i, (vlm, col) in enumerate(zip(d.columns, ("#2a6fdb", "#d9822b"))):
            b.barh(y + (i - 0.5) * 0.38, d[vlm], height=0.36, color=col, label=vlm)
        b.axvline(0, color="#444", lw=0.6)
        b.set_yticks(y)
        b.set_yticklabels(ORDER if j == 0 else [], fontsize=7)
        b.invert_yaxis()
        b.set_xlabel("energy saving vs Max-Fixed [class] [%]", fontsize=7)
        b.tick_params(labelsize=7)
        b.grid(axis="x", alpha=.3, lw=.5)
    h, l_ = ax[1, 0].get_legend_handles_labels()
    fig.legend(h, l_, fontsize=7, frameon=False, loc="center", ncol=2, bbox_to_anchor=(0.5, 0.675))
    fig.tight_layout(h_pad=3.0)
    fig.savefig(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--routes", default="*", help="glob of route stems in env_hil/scenarios/waypoints")
    ap.add_argument("--vlm", nargs="*", default=list(VLMS))
    ap.add_argument("--cpu", type=int, default=576)
    ap.add_argument("--q", type=float, default=1.0, help="latency quantile the policies plan with")
    ap.add_argument("--constraint", choices=["paper", "braking"], default="braking")
    ap.add_argument("--paper", default=str(PAPER))
    a = ap.parse_args()
    files = sorted(f for f in glob.glob(str(ROUTES / f"{a.routes}.yaml")))
    routes = [yaml.safe_load(open(f)) for f in files]
    robot = Robot(constraint=a.constraint)
    R = pd.concat([run(v, routes, a.cpu, a.q, robot) for v in a.vlm], ignore_index=True)
    RESULTS.mkdir(exist_ok=True)
    R.to_csv(RESULTS / "waypoint_events.csv", index=False)
    g = R.groupby(["vlm", "site", "route", "policy"])
    P = g.agg(E=("E", "sum"), E_comp=("E_comp", "sum"), E_mech=("E_mech", "sum"), T=("T", "sum"), dist=("D", "sum"),
              planned_stops=("planned_stop", "sum"), late_stops=("late_stop", "sum"), v=("v", "mean"),
              gpu=("gpu", "median"), res=("res", "mean"), D_safe=("D_safe", "mean")).reset_index()
    P["J"] = P.E / P.dist
    base = P[P.policy == REF].set_index(["vlm", "route"]).E
    P["save_max"] = 100 * (1 - P.E / base.reindex(pd.MultiIndex.from_frame(P[["vlm", "route"]])).values)
    orc = P[P.policy == "Oracle [opt]"].set_index(["vlm", "route"]).E
    P["gap_oracle"] = 100 * (P.E / orc.reindex(pd.MultiIndex.from_frame(P[["vlm", "route"]])).values - 1)
    P.to_csv(RESULTS / "waypoint_routes.csv", index=False)
    S = P.groupby(["vlm", "site", "policy"]).agg(
        routes=("route", "nunique"), J=("J", "mean"), save_max=("save_max", "mean"),
        save_min=("save_max", "min"), save_maxr=("save_max", "max"), gap_oracle=("gap_oracle", "mean"),
        T=("T", "mean"), planned_stops=("planned_stops", "mean"), late_stops=("late_stops", "mean"),
        v=("v", "mean"), gpu=("gpu", "median"), res=("res", "mean"), D_safe=("D_safe", "mean")).reset_index()
    S["policy"] = pd.Categorical(S.policy, ORDER, ordered=True)
    S = S.sort_values(["vlm", "site", "policy"])
    S.to_csv(RESULTS / "waypoint_summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    ev = R[R.policy == REF].drop_duplicates(["route", "event"])
    print(f"{len(routes)} routes, {len(ev)} decision events; constraint {a.constraint}, CPU {a.cpu} MHz, "
          f"plan with q={a.q}")
    print(S.round(2).to_string(index=False))
    figure(P, routes, Path(a.paper) / "figs" / "waypoint_eval.pdf")


if __name__ == "__main__":
    main()

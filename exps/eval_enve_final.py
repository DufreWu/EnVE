"""Final EnVE evaluation on the waypoint routes (consolidation; same routes, measured tables, observability and
QoS configurations as exps/eval_waypoint_qos.py, whose outputs are kept unchanged).

Per decision event: semantic feasibility first (every candidate W gets D_geo, D_qos, D_safe; W is feasible iff
D_safe(W) >= dsafe_min, no relaxation), then the energy optimisation over the feasible W, GPU clock, speed and
idle clock. Segment lengths are boundary-to-boundary (independent of W).
EnVE-cons (final default): frame-aware latency / energy predictor (methods.enve.Predictor frames=True), guard at
the largest leave-one-out under-prediction (guard_q = 1), idle at the lowest-power clock. Policies:
  main           Max-Fixed [class], Max-Adaptive [class], Max-Adaptive [opt], EnVE-1Clk [opt] (EnVE-cons with one
                 clock for request and idle), EnVE-cons [opt], Oracle [opt] (exact solver on the measured tables:
                 a reference for these tables, not a global optimum for real navigation)
  supplementary  Max-Fixed [max], EnVE-cons [class], EnVE-cons [read], EnVE-token [opt] (published predictor,
                 guard q 0.95), EnVE-token-cons [opt] (the QoS study's EnVE-cons), EnVE-frame [opt] (guard q 0.95)
Metrics per VLM / configuration / site / policy (results/enve_final_metrics.csv):
  coverage       event-level feasibility (own), complete-route feasibility (a route with one infeasible mandatory
                 decision is infeasible), events no W can serve
  energy         J [J/m] on the common serviceable event set (events every main policy serves), savings vs
                 Max-Fixed [class] and vs Max-Adaptive [opt] there (cluster-bootstrap CI over routes); complete-
                 mission energy and duration only on routes every main policy completes (n reported)
  timing         late stops per decision and per route (deadline violations), planned stops
  semantics      predicted per-decision success at the trigger (synthetic model; 1 under the geometric model), and
                 the predicted probability that every decision of a completed route is right
  choices        selected resolution, active and idle GPU-clock distributions

  python exps/eval_enve_final.py -> results/enve_final_raw.csv.gz, results/enve_final_metrics.csv,
                                    results/enve_final_missions.csv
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
from env_hil.waypoints import RES, load_spec  # noqa: E402
from exps.eval_tasks import MODELS  # noqa: E402
from exps.eval_waypoint_qos import QOS_FILE, ROUTES, _ratio_ci, cfg_name, configs, observability  # noqa: E402
from methods import sign_accuracy  # noqa: E402
from methods.enve import EnVE, Oracle, Profile, solve  # noqa: E402
from methods.joint_baselines import MaxAdaptive, MaxFixed  # noqa: E402
from methods.problem import Event, Robot  # noqa: E402
from utils.paths import RESULTS  # noqa: E402
from utils.vlm_data import MEASURED, Safety, at_tokens, load  # noqa: E402

VLMS = ("qwen25vl3b", "qwen3vl4b")
MAIN = [("Max-Fixed", "class"), ("Max-Adaptive", "class"), ("Max-Adaptive", "opt"), ("EnVE-1Clk", "opt"),
        ("EnVE-cons", "opt"), ("Oracle", "opt")]
SUPP = [("Max-Fixed", "max"), ("EnVE-cons", "class"), ("EnVE-cons", "read"), ("EnVE-token", "opt"),
        ("EnVE-token-cons", "opt"), ("EnVE-frame", "opt")]
POLICIES = MAIN + SUPP
ORDER = [f"{p} [{r}]" for p, r in POLICIES]
MAIN_L = [f"{p} [{r}]" for p, r in MAIN]
REF, REF2 = "Max-Fixed [class]", "Max-Adaptive [opt]"


def make_policies(prof, robot):
    def enve(name, frames, q, two=True):
        p = EnVE(prof, robot, two_clock=two, frames=frames, guard_q=q)
        p.name = name
        return p
    return {"Max-Fixed": MaxFixed(prof, robot), "Max-Adaptive": MaxAdaptive(prof, robot),
            "EnVE-1Clk": enve("EnVE-1Clk", True, 1.0, two=False), "EnVE-cons": enve("EnVE-cons", True, 1.0),
            "Oracle": Oracle(prof, robot), "EnVE-token": enve("EnVE-token", False, 0.95),
            "EnVE-token-cons": enve("EnVE-token-cons", False, 1.0), "EnVE-frame": enve("EnVE-frame", True, 0.95)}


class Runner:
    def __init__(self, vlm, cpu, q, robot):
        raw, agg, _ = load(MODELS[vlm][1], Safety(q=q))
        self.prof = Profile(agg, cpu, MEASURED)
        self.robot = robot
        self.samples = {k: d for k, d in raw.groupby(["cpu", "gpu", "inp"])}
        self.pols = make_policies(self.prof, robot)
        self._eval, self._plan = {}, {}

    def event(self, inp, n_act, ds, D, vmax):
        n_vis, n_txt = (int(x) for x in self.prof.inputs.loc[inp])
        return Event(inp, n_vis, n_txt, n_act, float(ds), float(D), float(vmax))

    def _meas(self, ev):
        p = self.prof
        return lambda f: (p.L(f, ev.inp, ev.n_act), p.E(f, ev.inp, ev.n_act))

    def plan(self, pname, ev):
        k = (pname, ev)
        if k not in self._plan:
            pol, p = self.pols[pname], self.prof
            if isinstance(pol, EnVE):
                J = solve(ev, p.gpus, lambda f: pol.predict(ev, f), p.p_idle, self.robot, f_idle=pol.idle_gpu)[2]
            elif isinstance(pol, Oracle):
                J = solve(ev, p.gpus, self._meas(ev), p.p_idle, self.robot, f_idle=pol.idle_gpu)[2]
            elif isinstance(pol, MaxAdaptive):
                J = solve(ev, [max(p.gpus)], self._meas(ev), p.p_idle, self.robot)[2]
            else:
                raise ValueError(pname)
            self._plan[k] = J
        return self._plan[k]

    def evaluate(self, pname, ev):
        k = (pname, ev)
        if k in self._eval:
            return self._eval[k]
        pol, prof, robot = self.pols[pname], self.prof, self.robot
        (c, g), v = pol.decide(ev)
        gi = pol.idle_gpu if pol.idle_gpu is not None else g
        s = self.samples[(c, g, ev.inp)]
        L = [float(at_tokens(ev.n_act, list(x), MEASURED)) / 1000 for x in s[[f"tta_{m}" for m in MEASURED]].values]
        E = [float(at_tokens(ev.n_act, list(x), MEASURED)) for x in s[[f"energy_{m}" for m in MEASURED]].values]
        seg = pd.DataFrame([robot.segment(l_, e_, prof.p_idle[gi], v, ev) for l_, e_ in zip(L, E)]).mean()
        Lp = pol.predict(ev, g)[0] if isinstance(pol, EnVE) else prof.L(g, ev.inp, ev.n_act)
        planned = bool(robot.segment(Lp, 0.0, prof.p_idle[gi], v, ev)["stop"])
        r = dict(gpu=g, idle_gpu=gi, v=v, E=seg.J * ev.D, E_comp=seg.J_comp * ev.D, E_mech=seg.J_mech * ev.D,
                 T=seg["T"], p_stop=seg.stop, planned_stop=planned, late_stop=0.0 if planned else seg.stop)
        self._eval[k] = r
        return r


def run(vlm, routes, cpu, q, robot, spec, Q):
    R = Runner(vlm, cpu, q, robot)
    cam = spec["camera"]
    rows = []
    for cfg in configs(Q):
        model = None if cfg["kind"] == "geometric" else sign_accuracy.get(vlm, cfg["model"], cfg["variant"])
        for r in routes:
            site = spec["sites"][r["site"]]
            for i, e in enumerate(r["events"]):
                labels = int(Q["labels"][r["site"]][e["cls"]])
                obs = observability(e, site, cam, labels, cfg, model)
                feas = [W for W in sorted(RES) if obs[W][3]]
                evs = {W: R.event(f"{RES[W]} x{int(e['n_img'])} t{int(e['n_txt'])}", int(e["n_act"]), obs[W][2],
                                  e["D"], e["v_max"]) for W in feas}
                base = dict(vlm=MODELS[vlm][0], config=cfg_name(cfg), kind=cfg["kind"], model=cfg["model"],
                            variant=cfg["variant"], q_min=cfg["q"], px_geo=cfg["px"], site=r["site"],
                            route=r["name"], event=i, cls=e["cls"], labels=labels, n_img=int(e["n_img"]), D=e["D"],
                            n_feasible_W=len(feas))
                for pname, rule in POLICIES:
                    if rule == "class":
                        W = int(e["res_class"]) if int(e["res_class"]) in feas else None
                    elif rule == "max":
                        W = 672 if 672 in feas else None
                    elif rule == "read":
                        W = min(feas, key=lambda w: (-round(obs[w][2], 9), w)) if feas else None
                    else:
                        W = min(feas, key=lambda w: (R.plan(pname, evs[w]), w)) if feas else None
                    row = dict(base, policy=f"{pname} [{rule}]", feasible=W is not None)
                    if W is not None:
                        row.update(W=W, D_safe=obs[W][2], success=obs[W][4], **R.evaluate(pname, evs[W]))
                    rows.append(row)
    return pd.DataFrame(rows)


def metrics(D, rng):
    keys = ["vlm", "config", "kind", "model", "variant", "q_min", "px_geo", "site"]
    out, missions = [], []
    for kv, g in D.groupby(keys, dropna=False):
        ok = g.pivot_table(index=["route", "event"], columns="policy", values="feasible", aggfunc="first")
        common = ok[MAIN_L].all(axis=1)
        E = g.pivot_table(index=["route", "event"], columns="policy", values="E", aggfunc="first")
        route_ok = ok.groupby(level="route").all()
        routes_common = route_ok[MAIN_L].all(axis=1)
        rc = list(routes_common[routes_common].index)
        Rt = g[g.route.isin(rc)].groupby(["route", "policy"]).agg(E=("E", "sum"), T=("T", "sum"), D=("D", "sum"),
                                                                   late=("late_stop", "sum")).reset_index()
        for pol in ORDER:
            h = g[g.policy == pol].set_index(["route", "event"])
            own = h[h.feasible]
            r = dict(zip(keys, kv), policy=pol, main=pol in MAIN_L, n_events=len(h), n_routes=g.route.nunique(),
                     event_feasibility=float(h.feasible.mean()), route_feasibility=float(route_ok[pol].mean()),
                     events_no_W=float((g[g.policy == REF].n_feasible_W == 0).mean()),
                     common_events=int(common.sum()), common_routes=len(rc))
            idx = common[common].index
            for tag, ref in (("mf", REF), ("ma", REF2)):
                if len(idx) == 0 or E.loc[idx, pol].isna().any():
                    r.update({f"save_{tag}": np.nan, f"save_{tag}_lo": np.nan, f"save_{tag}_hi": np.nan})
                    continue
                t = pd.DataFrame({"num": E.loc[idx, pol], "den": E.loc[idx, ref]}).reset_index()
                pt, lo, hi = _ratio_ci(t, "num", "den", rng)
                r.update({f"save_{tag}": pt, f"save_{tag}_lo": lo, f"save_{tag}_hi": hi})
            hc = h.loc[idx] if len(idx) else h.iloc[:0]
            hc = hc[hc.feasible]
            r.update(J_common=hc.E.sum() / hc.D.sum() if len(hc) == len(idx) and len(idx) else np.nan,
                     T_per_m_common=hc["T"].sum() / hc.D.sum() if len(hc) == len(idx) and len(idx) else np.nan)
            m = Rt[Rt.policy == pol]
            r.update(mission_E_kJ=m.E.mean() / 1000 if len(m) else np.nan, mission_T_s=m["T"].mean() if len(m) else np.nan,
                     mission_J=m.E.sum() / m.D.sum() if len(m) else np.nan)
            if len(own):
                succ_route = own.success.groupby(level="route").prod()
                fr = route_ok[pol]
                succ_route = succ_route[succ_route.index.isin(fr[fr].index)]
                r.update(late_stop_rate=own.late_stop.mean(), late_stops_per_route=own.late_stop.groupby(level="route").sum().mean(),
                         planned_stop_rate=own.planned_stop.mean(), success_mean=own.success.mean(),
                         success_min=own.success.min(),
                         route_all_correct=succ_route.mean() if len(succ_route) else np.nan,
                         W_mean=own.W.mean(), D_safe_mean=own.D_safe.mean(), v_mean=own.v.mean(),
                         **{f"W{w}": (own.W == w).mean() for w in sorted(RES)},
                         **{f"gpu{f}": (own.gpu == f).mean() for f in sorted(D.gpu.dropna().unique().astype(int))},
                         **{f"idle{f}": (own.idle_gpu == f).mean() for f in sorted(D.idle_gpu.dropna().unique().astype(int))})
            out.append(r)
        Rt = Rt.assign(**dict(zip(keys, kv)))
        missions.append(Rt)
    M = pd.DataFrame(out)
    M["policy"] = pd.Categorical(M.policy, ORDER, ordered=True)
    return M.sort_values(keys + ["policy"]), pd.concat(missions, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--routes", default="*")
    ap.add_argument("--vlm", nargs="*", default=list(VLMS))
    ap.add_argument("--cpu", type=int, default=576)
    ap.add_argument("--q", type=float, default=1.0)
    ap.add_argument("--out", default=str(RESULTS))
    a = ap.parse_args()
    routes = [yaml.safe_load(open(f)) for f in sorted(glob.glob(str(ROUTES / f"{a.routes}.yaml")))]
    spec, Q = load_spec(), yaml.safe_load(QOS_FILE.read_text())
    robot = Robot(constraint="braking")
    D = pd.concat([run(v, routes, a.cpu, a.q, robot, spec, Q) for v in a.vlm], ignore_index=True)
    out = Path(a.out)
    D.to_csv(out / "enve_final_raw.csv.gz", index=False)
    M, Ms = metrics(D, np.random.default_rng(20261207))
    M.to_csv(out / "enve_final_metrics.csv", index=False)
    Ms.to_csv(out / "enve_final_missions.csv", index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 300)
    c = ["vlm", "config", "site", "policy", "event_feasibility", "route_feasibility", "save_mf", "save_ma",
         "late_stop_rate", "W_mean", "success_mean"]
    print(M[M.config.isin(["geo10", "insp-nominal-q0.90"]) & M.main][c].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

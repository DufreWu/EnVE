"""Waypoint study under a semantic QoS requirement (sensitivity analysis on a PROVISIONAL, SYNTHETIC accuracy model).

The ideal-observability study (exps/eval_waypoints.py: a 10-px-high text is read correctly, results/waypoint_*.csv)
is kept unchanged. Here each junction and candidate width W in {224, 336, 448, 672} gets (env_hil/scenarios/
waypoint_qos.yaml):
    D_geo(W)   geometric observability: text >= px_geo pixels high (h W / (2 tan(fov/2) px_geo))
    D_qos(W)   semantic observability: the per-decision success probability of methods/sign_accuracy.py (synthetic
               probes, chance-corrected, nominal or conservative fit) reaches q_min (h W / (2 tan(fov/2) p_req))
    D_safe(W)  = min(straight approach, dsafe_max, D_geo, D_qos): the trigger (observation position) is
               s_boundary - D_safe(W), the farthest point meeting both; W is feasible iff D_safe(W) >= dsafe_min.
The segment length D (previous decision boundary to this one) does not depend on W. The robot's braking rule
and speed limits are those of the ideal study. Configurations:
    semantic   model (insp | vln) x fit (nominal | conservative) x q_min (0.70 / 0.80 / 0.90 / 0.95), px_geo = 10
    geometric  px_geo in {10, 15, 20, 30}, no semantic model (perfect recognition above the threshold)
Resolution rules (no relaxation: an event with no feasible W is infeasible for the policy):
    class  the junction class's resolution, fixed (not raised); infeasible if it cannot meet the requirement
    max    672 px
    read   the smallest feasible W with the earliest feasible trigger (largest D_safe)
    opt    the feasible W minimising the policy's own planned J (jointly with GPU clock, speed and, for EnVE /
           Oracle, the idle clock)
Policies: Max-Fixed [class], Max-Fixed [max], Max-Adaptive [class], Max-Adaptive [opt], EnVE-1Clk [opt],
EnVE [class], EnVE [read], EnVE [opt], EnVE-cons [opt] (latency guard at the largest leave-one-out
under-prediction, exps/waypoint_latency_audit.py), Oracle [opt]. Replay as in exps/eval_waypoints.py (every
measured repetition, braking rule, DARO drive model).
Comparisons (pooled energy over events, per VLM / configuration / site):
    common set   events where every policy is feasible (= the class resolution is feasible): saving vs
                 Max-Fixed [class] and vs Max-Adaptive [opt]
    opt set      events where some W is feasible: saving vs Max-Adaptive [opt] of the non-class policies
    infeasible   share of events / routes a policy cannot serve at the requirement, events no W can serve
CIs: cluster bootstrap over routes (1000 reps).

  python exps/eval_waypoint_qos.py   -> results/waypoint_qos_raw.csv, waypoint_qos_summary.csv (insp model),
                                        waypoint_qos_sensitivity.csv (geometric thresholds, vln proxy),
                                        waypoint_qos_selection.csv (W / trigger distributions),
                                        paper/figs/waypoint_qos_*.pdf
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
from env_hil.waypoints import RES, load_spec, readable  # noqa: E402
from exps.eval_tasks import MODELS  # noqa: E402
from exps.eval_waypoints import ROUTES, EnVE1Clk, plan_J, plan_L  # noqa: E402
from methods import sign_accuracy  # noqa: E402
from methods.enve import EnVE, Oracle, Predictor, Profile  # noqa: E402
from methods.joint_baselines import MaxAdaptive, MaxFixed  # noqa: E402
from methods.problem import Event, Robot  # noqa: E402
from utils.paths import PAPER, RESULTS  # noqa: E402
from utils.vlm_data import MEASURED, Safety, at_tokens, load  # noqa: E402

QOS_FILE = Path(__file__).resolve().parents[1] / "env_hil" / "scenarios" / "waypoint_qos.yaml"
VLMS = ("qwen25vl3b", "qwen3vl4b")
POLICIES = [("Max-Fixed", "class"), ("Max-Fixed", "max"), ("Max-Adaptive", "class"), ("Max-Adaptive", "opt"),
            ("EnVE-1Clk", "opt"), ("EnVE", "class"), ("EnVE", "read"), ("EnVE", "opt"), ("EnVE-cons", "opt"),
            ("Oracle", "opt")]
ORDER = [f"{p} [{r}]" for p, r in POLICIES]
REF, REF2 = "Max-Fixed [class]", "Max-Adaptive [opt]"


class EnVECons(EnVE):
    """EnVE with the conservative latency guard (q = 1 of the leave-one-out under-prediction per clock)."""
    name = "EnVE-cons"

    def predictor(self, inp):
        if inp not in self._pred:
            self._pred[inp] = Predictor(self.prof, exclude=(inp,), q=1.0)
        return self._pred[inp]


def configs(Q):
    out = [dict(kind="geometric", model="none", variant="-", q=np.nan, px=px) for px in Q["px_geo_sensitivity"]]
    out += [dict(kind="semantic", model=m, variant=v, q=q, px=Q["px_geo"]) for m in Q["models"]
            for v in Q["variants"] for q in Q["q_min"]]
    return out


def cfg_name(c):
    return f"geo{c['px']}" if c["kind"] == "geometric" else f"{c['model']}-{c['variant']}-q{c['q']:.2f}"


def observability(e, site, cam, labels, cfg, model):
    """{W: (D_geo, D_qos, D_safe, feasible, success at the trigger)}"""
    a = min(float(e["approach"]), float(site["dsafe"][1]))
    k = 2 * np.tan(np.radians(cam["fov_deg"]) / 2)
    h = float(e["sign_text_h"])
    out = {}
    for W in sorted(RES):
        dg = float(readable(h, W, cam["fov_deg"], cfg["px"]))
        if model is None:
            dq = np.inf
        else:
            pr = model.p_req(cfg["q"], labels)
            dq = h * W / (k * pr) if np.isfinite(pr) else 0.0
        ds = min(a, dg, dq)
        ok = ds >= float(site["dsafe"][0]) - 1e-9
        s = (model.r(h * W / (k * ds), labels) if model is not None and ds > 0 else (1.0 if ok else 0.0))
        out[W] = (dg, dq, ds, ok, s)
    return out


class Runner:
    def __init__(self, vlm, cpu, q, robot):
        raw, agg, _ = load(MODELS[vlm][1], Safety(q=q))
        self.prof = prof = Profile(agg, cpu, MEASURED)
        self.robot = robot
        self.samples = {k: d for k, d in raw.groupby(["cpu", "gpu", "inp"])}
        P = {"Max-Fixed": MaxFixed(prof, robot), "Max-Adaptive": MaxAdaptive(prof, robot),
             "EnVE-1Clk": EnVE1Clk(prof, robot), "EnVE": EnVE(prof, robot), "EnVE-cons": EnVECons(prof, robot),
             "Oracle": Oracle(prof, robot)}
        self.pols = P
        self._eval, self._plan = {}, {}

    def event(self, inp, n_act, ds, D, vmax):
        n_vis, n_txt = (int(x) for x in self.prof.inputs.loc[inp])
        return Event(inp, n_vis, n_txt, n_act, float(ds), float(D), float(vmax))

    def plan(self, pname, ev):
        k = (pname, ev)
        if k not in self._plan:
            self._plan[k] = plan_J(self.pols[pname], self.prof, self.robot, ev)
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
        planned = bool(robot.segment(plan_L(pol, prof, g, ev), 0.0, prof.p_idle[gi], v, ev)["stop"])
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
                            route=r["name"], event=i, cls=e["cls"], labels=labels,
                            labels_extrapolated=bool(model.extrapolated(labels)) if model else False,
                            n_img=int(e["n_img"]), approach=e["approach"], sign_text_h=e["sign_text_h"], D=e["D"],
                            v_max=e["v_max"], n_feasible_W=len(feas), W_min_feasible=min(feas) if feas else np.nan)
                for pname, rule in POLICIES:
                    if rule == "class":
                        W = int(e["res_class"]) if int(e["res_class"]) in feas else None
                    elif rule == "max":
                        W = 672 if 672 in feas else None
                    elif rule == "read":
                        W = (min(feas, key=lambda w: (-round(obs[w][2], 9), w)) if feas else None)
                    else:
                        W = min(feas, key=lambda w: (R.plan(pname, evs[w]), w)) if feas else None
                    row = dict(base, policy=f"{pname} [{rule}]", base_policy=pname, rule=rule, feasible=W is not None)
                    if W is None:
                        Wc = int(e["res_class"]) if rule == "class" else 672
                        row.update(W=Wc, D_geo=obs[Wc][0], D_qos=obs[Wc][1], D_safe=obs[Wc][2], success=obs[Wc][4])
                    else:
                        row.update(W=W, D_geo=obs[W][0], D_qos=obs[W][1], D_safe=obs[W][2], success=obs[W][4],
                                   **R.evaluate(pname, evs[W]))
                    rows.append(row)
    return pd.DataFrame(rows)


def _ratio_ci(g, num, den, rng, B=1000):
    """1 - sum(num) / sum(den) [%] with a cluster bootstrap over routes."""
    routes = g.route.unique()
    if len(routes) == 0 or g[den].sum() <= 0:
        return np.nan, np.nan, np.nan
    by = g.groupby("route")[[num, den]].sum()
    a, b = by[num].values, by[den].values
    pt = 100 * (1 - a.sum() / b.sum())
    idx = rng.integers(0, len(a), (B, len(a)))
    bs = 100 * (1 - a[idx].sum(1) / b[idx].sum(1))
    return pt, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def summarize(D):
    rng = np.random.default_rng(20261206)
    out = []
    keys = ["vlm", "config", "kind", "model", "variant", "q_min", "px_geo", "site"]
    for kv, g in D.groupby(keys, dropna=False):
        ev_ok = g.pivot_table(index=["route", "event"], columns="policy", values="feasible", aggfunc="first")
        common = ev_ok.all(axis=1)
        optset = ev_ok[REF2]
        E = g.pivot_table(index=["route", "event"], columns="policy", values="E", aggfunc="first")
        n_ev = len(ev_ok)
        routes_all = g.route.unique()
        for pol in ORDER:
            h = g[g.policy == pol].set_index(["route", "event"])
            f = h.feasible
            r = dict(zip(keys, kv), policy=pol, n_events=n_ev, n_routes=len(routes_all),
                     infeasible_events=float(1 - f.mean()),
                     feasible_routes=float(f.groupby(level="route").all().mean()),
                     no_W_events=float((g[g.policy == REF].n_feasible_W == 0).mean()),
                     common_events=int(common.sum()), opt_events=int(optset.sum()))
            for tag, mask, ref in (("common", common, REF), ("common_ma", common, REF2), ("opt_ma", optset, REF2)):
                if ref not in E or mask.sum() == 0 or (tag == "opt_ma" and pol.endswith("[class]")):
                    r.update({f"save_{tag}": np.nan, f"save_{tag}_lo": np.nan, f"save_{tag}_hi": np.nan})
                    continue
                idx = mask[mask].index
                t = pd.DataFrame({"num": E.loc[idx, pol], "den": E.loc[idx, ref]}).reset_index()
                if t.num.isna().any():
                    r.update({f"save_{tag}": np.nan, f"save_{tag}_lo": np.nan, f"save_{tag}_hi": np.nan})
                    continue
                pt, lo, hi = _ratio_ci(t, "num", "den", rng)
                r.update({f"save_{tag}": pt, f"save_{tag}_lo": lo, f"save_{tag}_hi": hi})
            own = h[h.feasible]
            r.update(J_common=(h.loc[common[common].index].E.sum() / h.loc[common[common].index].D.sum())
                     if common.sum() else np.nan,
                     J_opt=(h.loc[optset[optset].index].E.sum() / h.loc[optset[optset].index].D.sum())
                     if optset.sum() and not pol.endswith("[class]") else np.nan,
                     late_stop_rate=own.late_stop.mean() if len(own) else np.nan,
                     planned_stop_rate=own.planned_stop.mean() if len(own) else np.nan,
                     late_stops_per_route=own.late_stop.sum() / max(own.reset_index().route.nunique(), 1),
                     W_mean=own.W.mean() if len(own) else np.nan,
                     **{f"W{w}_share": (own.W == w).mean() if len(own) else np.nan for w in sorted(RES)},
                     D_safe_mean=own.D_safe.mean() if len(own) else np.nan,
                     D_safe_median=own.D_safe.median() if len(own) else np.nan,
                     success_min=own.success.min() if len(own) else np.nan)
            out.append(r)
    S = pd.DataFrame(out)
    S["policy"] = pd.Categorical(S.policy, ORDER, ordered=True)
    return S.sort_values(["vlm", "kind", "model", "variant", "q_min", "px_geo", "site", "policy"])


def selection(D):
    """W and trigger-distance distribution of the opt policies per class (warehouse focus)."""
    d = D[D.feasible & D.rule.isin(["opt", "class"])]
    g = d.groupby(["vlm", "config", "site", "cls", "policy"])
    S = g.agg(n=("W", "size"), W_mean=("W", "mean"), D_safe_mean=("D_safe", "mean"),
              D_safe_p10=("D_safe", lambda x: x.quantile(.1)), D_safe_p90=("D_safe", lambda x: x.quantile(.9)),
              late_stop_rate=("late_stop", "mean"), success_mean=("success", "mean")).reset_index()
    for w in sorted(RES):
        S[f"W{w}"] = g.W.apply(lambda x: (x == w).mean()).values
    inf = D.groupby(["vlm", "config", "site", "cls", "policy"]).feasible.apply(lambda x: 1 - x.mean())
    S = S.merge(inf.rename("infeasible").reset_index(), how="right", on=["vlm", "config", "site", "cls", "policy"])
    return S[S.policy.isin(["EnVE [opt]", "Oracle [opt]", "Max-Adaptive [opt]", "Max-Fixed [class]"])]


# ------------------------------------------------------------------------------------------------- figures
COL = {"Max-Fixed [class]": "#7f7f7f", "Max-Fixed [max]": "#bcbd22", "Max-Adaptive [opt]": "#2a6fdb",
       "EnVE-1Clk [opt]": "#17becf", "EnVE [class]": "#9467bd", "EnVE [opt]": "#d62728", "EnVE-cons [opt]": "#ff7f0e",
       "Oracle [opt]": "#2ca02c", "EnVE [read]": "#8c564b", "Max-Adaptive [class]": "#aec7e8"}


def _qaxis(S, model="insp"):
    s = S[(S.kind == "semantic") & (S.model == model)]
    g = S[(S.kind == "geometric") & (S.px_geo == 10)].assign(q_min=0.6, variant="nominal")
    g2 = g.assign(variant="conservative")
    return pd.concat([g, g2, s])


def figures(S, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir.mkdir(parents=True, exist_ok=True)
    T = _qaxis(S)
    vlms, sites = list(dict.fromkeys(T.vlm)), ["office", "warehouse", "hospital"]
    xt = [0.6, 0.7, 0.8, 0.9, 0.95]
    xl = ["geo\n10px", "0.70", "0.80", "0.90", "0.95"]

    def grid(metric, pols, ylabel, fname, title, ref_line=None, ylim=None):
        fig, ax = plt.subplots(len(vlms), len(sites), figsize=(10, 5.6), sharex=True, sharey="row" if ylim is None else True,
                               squeeze=False)
        for i, v in enumerate(vlms):
            for j, s in enumerate(sites):
                a = ax[i, j]
                for pol in pols:
                    for var, ls in (("nominal", "-"), ("conservative", "--")):
                        d = T[(T.vlm == v) & (T.site == s) & (T.policy == pol) & (T.variant == var)].sort_values("q_min")
                        if d[metric].notna().any():
                            a.plot(d.q_min, d[metric], ls, marker="o", ms=3.5, lw=1.6, color=COL[pol],
                                   label=f"{pol} ({var})")
                if ref_line is not None:
                    a.axhline(ref_line, color="#444", lw=0.6)
                a.set_xticks(xt)
                a.set_xticklabels(xl, fontsize=7)
                a.tick_params(labelsize=7)
                a.grid(alpha=.3, lw=.5)
                if ylim:
                    a.set_ylim(*ylim)
                if i == 0:
                    a.set_title(s, fontsize=9)
                if j == 0:
                    a.set_ylabel(f"{v}\n{ylabel}", fontsize=8)
                if i == len(vlms) - 1:
                    a.set_xlabel("required success q_min (insp proxy)", fontsize=7)
        fig.suptitle(title + "  (solid: nominal fit, dashed: conservative 95 % lower bound; missing = infeasible)",
                     fontsize=8.5)
        hl = {}
        for a in ax.flat:
            for hh, ll in zip(*a.get_legend_handles_labels()):
                hl.setdefault(ll, hh)
        h, l_ = list(hl.values()), list(hl)
        if not l_:
            plt.close(fig)
            return
        fig.legend(h, l_, fontsize=7, frameon=False, loc="lower center", ncol=min(4, len(l_)))
        fig.tight_layout(rect=(0, 0.08 + 0.025 * (len(l_) > 4), 1, 0.96))
        fig.savefig(figdir / fname)
        plt.close(fig)

    grid("J_opt", ["Max-Fixed [max]", "Max-Adaptive [opt]", "EnVE [opt]", "Oracle [opt]"], "J [J/m], opt set",
         "waypoint_qos_energy.pdf", "Energy per metre vs semantic QoS requirement")
    grid("W_mean", ["Max-Adaptive [opt]", "EnVE [opt]", "Oracle [opt]"], "mean selected W [px]",
         "waypoint_qos_resolution.pdf", "Selected resolution vs QoS")
    grid("D_safe_mean", ["Max-Fixed [class]", "EnVE [opt]", "Oracle [opt]"], "mean D_safe [m]",
         "waypoint_qos_distance.pdf", "Observation distance (trigger before the boundary) vs QoS")
    grid("save_common", ["Max-Adaptive [opt]", "EnVE [class]", "EnVE [opt]", "Oracle [opt]"],
         "saving vs Max-Fixed [class] [%]", "waypoint_qos_saving.pdf",
         "Energy saving vs Max-Fixed [class] on the common feasible set", ref_line=0)
    grid("save_opt_ma", ["EnVE-1Clk [opt]", "EnVE [opt]", "EnVE-cons [opt]", "Oracle [opt]"],
         "saving vs Max-Adaptive [opt] [%]", "waypoint_qos_vs_maxadaptive.pdf",
         "Relative saving vs Max-Adaptive [opt] (events where some resolution is feasible)", ref_line=0)
    grid("late_stop_rate", ["Max-Adaptive [opt]", "EnVE [opt]", "EnVE-cons [opt]", "Oracle [opt]"],
         "late stops per decision", "waypoint_qos_deadline.pdf", "Deadline violations (late stops) vs QoS")
    grid("infeasible_events", ["Max-Fixed [class]", "Max-Fixed [max]"], "infeasible share of decisions",
         "waypoint_qos_feasibility.pdf", "Decisions a fixed resolution cannot serve ([max] = no resolution can)",
         ylim=(-0.03, 1.03))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--routes", default="*")
    ap.add_argument("--vlm", nargs="*", default=list(VLMS))
    ap.add_argument("--cpu", type=int, default=576)
    ap.add_argument("--q", type=float, default=1.0, help="latency quantile the policies plan with")
    ap.add_argument("--paper", default=str(PAPER))
    a = ap.parse_args()
    files = sorted(glob.glob(str(ROUTES / f"{a.routes}.yaml")))
    routes = [yaml.safe_load(open(f)) for f in files]
    spec, Q = load_spec(), yaml.safe_load(QOS_FILE.read_text())
    robot = Robot(constraint="braking")
    D = pd.concat([run(v, routes, a.cpu, a.q, robot, spec, Q) for v in a.vlm], ignore_index=True)
    D.to_csv(RESULTS / "waypoint_qos_raw.csv", index=False)
    S = summarize(D)
    prim = (S.kind == "semantic") & (S.model == "insp")
    S[prim].to_csv(RESULTS / "waypoint_qos_summary.csv", index=False)
    S[~prim].to_csv(RESULTS / "waypoint_qos_sensitivity.csv", index=False)
    selection(D).to_csv(RESULTS / "waypoint_qos_selection.csv", index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 500)
    cols = ["vlm", "config", "site", "policy", "infeasible_events", "feasible_routes", "save_common", "save_opt_ma",
            "late_stop_rate", "W_mean", "D_safe_mean"]
    key = S.policy.isin(["Max-Fixed [class]", "Max-Adaptive [opt]", "EnVE [opt]", "Oracle [opt]"])
    print(S[key][cols].round(2).to_string(index=False))
    figures(S, Path(a.paper) / "figs")


if __name__ == "__main__":
    main()

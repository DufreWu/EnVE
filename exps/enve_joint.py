r"""EnVE joint optimisation of the spatial inference interval, GPU frequency and motion speed under the frozen
Semantic QoS Model (SQM) — energy per distance, discrete enumeration (no learning).

Computing model (Jetson Orin NX, CPU 576 MHz; data/vlm_matrix*.csv; semantic task input 448x336, 1 image, short
prompt (t32 row), 2 output tokens = linear interpolation between the measured 1- and 8-token points):
  L(f)      = l0 + l1 / f                          inference latency [s], f in GHz
  P_act(f)  = p0 + p1 f + p2 f^2                   mean board power during a request [W];  E_req(f) = P_act(f) L(f)
            (energy fits use repetitions >= 1: repetition 0 carries a warm-up energy excess, reported separately)
  P_idle(f) = i0 + i1 f + i2 f^2                   idle board power [W]
  E_dyn(f)  = E_req(f) - P_idle(f_idle) L(f)       dynamic inference energy above the idle floor [J]
  planning latency L_plan(f) = L(f) (1 + kappa), kappa = largest relative excess of a measured repetition over the fit
Motion model (DARO drive train, methods/loco.py): P_mech(v) = (b0 + b1 v + b3 v^3) (1 + beta dT_ss(v)); steady-speed
polynomial measured on the lab robot (0.5-5.0 m/s), raw data not in the repository -> fit error not computable here.

Decision (ds, f, v), f = (f_act, f_idle): ds in the SQM candidate set {0.1, ..., 3.0} m, f in the 7 measured clocks, v in [0.5, v_max]
(0.05 m/s grid; primary v_min = 0.5 m/s = start of the motor fit's validity range; sensitivity v_min = 0.1 m/s
uses the extrapolated motor polynomial). GPU frequency = the clock pair (f_act during a request, f_idle between
requests), both searched over the 7 clocks; policies without DVFS run one clock (918 / 918).
Objective: J = [E_req(f) + P_idle(f_idle) (ds / v - L(f)) + P_mech(v) ds / v] / ds            [J/m]
Constraints:
  QoS        recall_lo(ds) >= R_min  and  FAR_hi(ds; D) <= F_max          (frozen SQM, conservative variant B4c)
  C1 latency ds / v >= L_plan(f)                    (one request per interval; the sampling grid is kept)
  C2 response v (L_plan(f) + t_act) + v^2 / (2 a) <= D_resp     (the robot can stop for inspection within D_resp after
             the confirming capture; D_resp = 3.0 m: the camera sees a target at lateral 2.6 m from >= 3.47 m ahead,
             minus a 0.5 m margin)
  bounds     f in F, 0.5 <= v <= v_max
Empty QoS feasible set or no (f, v) satisfying C1 / C2 -> "infeasible" (thresholds are never relaxed).

Policies: Fixed (918/918, v 1.0, ds_fix = smallest candidate >= v L_plan(918)), DVFS-only (ds_fix, v 1.0,
(f_act, f_idle) opt), Motion-only (ds_fix, 918/918, v opt), Interval-only (ds opt under QoS, 918/918, v 1.0),
Interval+Speed (ds, v opt, 918/918), Joint (ds, (f_act, f_idle), v opt).
Fixed-ds policies do not consult the SQM: if ds_fix is outside the conservative feasible set they are flagged
"QoS violated".

    python exps/enve_joint.py models | optimise
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).parent))
from methods.loco import DaroMotor  # noqa: E402
import obs13_seq as S  # noqa: E402
import obs13_sqm as SQ  # noqa: E402

RES = S.RESULTS
DATA = Path(__file__).resolve().parents[1] / "data"
SRC = {"qwen25vl3b": ("vlm_matrix.csv", "vlm_matrix_idle.csv"),
       "qwen3vl4b": ("vlm_matrix_qwen3vl4b.csv", "vlm_matrix_qwen3vl4b_idle.csv")}
CPU, F_IDLE = 576, 306
T_ACT, A_DEC, D_RESP = 0.05, 2.0, 3.0
V_MIN = 0.5
MOTOR = DaroMotor()
DS = np.array(S.INTERVALS, float)


# ------------------------------------------------------------------------------------------------ computing model
def profile(vlm):
    d = pd.read_csv(DATA / SRC[vlm][0])
    d = d[(d.res_w == 448) & (d.n_img == 1) & (d.n_txt_target == 32) & (d.cpu == CPU) & (d.gpu > 0)].copy()
    d["L"] = (d.tta_1 + (d.tta_8 - d.tta_1) / 7) / 1000
    d["E"] = d.energy_1 + (d.energy_8 - d.energy_1) / 7
    d["P"] = d.E / d.L
    i = pd.read_csv(DATA / SRC[vlm][1])
    i = i[i.cpu == CPU][["gpu", "idle_w"]]
    return d[["gpu", "rep", "L", "E", "P"]], i


def _ls(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def _design(kind, f):
    f = np.asarray(f, float) / 1000.0
    return np.column_stack([np.ones_like(f), 1 / f]) if kind == "L" else np.column_stack([np.ones_like(f), f, f * f])


def fit_compute(vlm):
    d, i = profile(vlm)
    par, err = {}, {}
    dE = d[d.rep >= 1]          # rep 0 carries a warm-up energy excess (latency unaffected): energy fits use rep >= 1
    for kind, X, y, fs in (("L", d.gpu, d.L, d.gpu), ("P_act", dE.gpu, dE.P, dE.gpu),
                           ("P_idle", i.gpu, i.idle_w, i.gpu)):
        X, y, fs = np.asarray(X, float), np.asarray(y, float), np.asarray(fs, float)
        b = _ls(_design("L" if kind == "L" else "Q", X), y)
        yh = _design("L" if kind == "L" else "Q", X) @ b
        lofo = []
        for f0 in np.unique(fs):
            m = fs != f0
            bb = _ls(_design("L" if kind == "L" else "Q", X[m]), y[m])
            lofo += list(np.abs(_design("L" if kind == "L" else "Q", X[~m]) @ bb - y[~m]) / y[~m])
        par[kind] = b.tolist()
        err[kind] = dict(rmse=float(np.sqrt(np.mean((yh - y) ** 2))), mape=float(np.mean(np.abs(yh - y) / y)),
                         max_ape=float(np.max(np.abs(yh - y) / y)), lofo_mape=float(np.mean(lofo)),
                         lofo_max_ape=float(np.max(lofo)), n=int(len(y)))
    # request energy error (E = P_act L) and planning margin kappa
    Lh = _design("L", d.gpu) @ np.array(par["L"])
    Eh = (_design("Q", d.gpu) @ np.array(par["P_act"])) * Lh
    m = (d.rep >= 1).to_numpy()
    err["E_req"] = dict(rmse=float(np.sqrt(np.mean((Eh[m] - d.E[m]) ** 2))),
                        mape=float(np.mean(np.abs(Eh[m] - d.E[m]) / d.E[m])),
                        max_ape=float(np.max(np.abs(Eh[m] - d.E[m]) / d.E[m])), n=int(m.sum()),
                        rep0_excess_J=[float(x) for x in (d.E[~m].to_numpy() - Eh[~m])])
    kappa = float(max(0.0, np.max(d.L / Lh - 1)))
    return dict(vlm=vlm, params=par, errors=err, kappa=kappa, cpu=CPU, n_reps=int(d.groupby("gpu").size().min()),
                clocks=sorted(int(x) for x in d.gpu.unique()))


class Compute:
    def __init__(self, fit):
        self.fit = fit
        self.clocks = fit["clocks"]

    def L(self, f):
        return float((_design("L", [f]) @ np.array(self.fit["params"]["L"]))[0])

    def L_plan(self, f):
        return self.L(f) * (1 + self.fit["kappa"])

    def P_act(self, f):
        return float((_design("Q", [f]) @ np.array(self.fit["params"]["P_act"]))[0])

    def E_req(self, f):
        return self.P_act(f) * self.L(f)

    def P_idle(self, f):
        return float((_design("Q", [f]) @ np.array(self.fit["params"]["P_idle"]))[0])

    def E_dyn(self, f, f_idle=F_IDLE):
        return self.E_req(f) - self.P_idle(f_idle) * self.L(f)


def p_mech(v):
    return float(MOTOR.p(v))


# ------------------------------------------------------------------------------------------------ optimiser
def J(cm, ds, f, v, fi=F_IDLE):
    T = ds / v
    return (cm.E_req(f) + cm.P_idle(fi) * (T - cm.L(f)) + p_mech(v) * T) / ds


def feasible_motion(cm, ds, f, v):
    Lp = cm.L_plan(f)
    return (ds / v >= Lp - 1e-9) and (v * (Lp + T_ACT) + v * v / (2 * A_DEC) <= D_RESP + 1e-9)


def solve(cm, qos_set, v_max, policy, v_min=V_MIN):
    """qos_set: conservative feasible ds values. Returns dict (status, ds, f, v, J, qos_ok)."""
    fmax = max(cm.clocks)
    vs = np.round(np.arange(v_min, v_max + 1e-9, 0.05), 3)
    ds_fix = float(DS[DS >= 1.0 * cm.L_plan(fmax) - 1e-9].min())
    hi = [(fmax, fmax)]                                      # single clock, no DVFS
    dv = [(f, fi) for f in cm.clocks for fi in cm.clocks]    # active / idle clock pair
    if policy == "Fixed":
        cands = [(ds_fix, f, fi, 1.0) for f, fi in hi]
    elif policy == "DVFS-only":
        cands = [(ds_fix, f, fi, 1.0) for f, fi in dv]
    elif policy == "Motion-only":
        cands = [(ds_fix, f, fi, v) for f, fi in hi for v in vs]
    elif policy == "Interval-only":
        cands = [(ds, f, fi, 1.0) for ds in qos_set for f, fi in hi]
    elif policy == "Interval+Speed":
        cands = [(ds, f, fi, v) for ds in qos_set for f, fi in hi for v in vs]
    elif policy == "Joint":
        cands = [(ds, f, fi, v) for ds in qos_set for f, fi in dv for v in vs]
    else:
        raise ValueError(policy)
    best = None
    for ds, f, fi, v in cands:
        if v > v_max + 1e-9 or not feasible_motion(cm, ds, f, v):
            continue
        j = J(cm, ds, f, v, fi)
        if best is None or j < best[0]:
            best = (j, ds, f, fi, v)
    if best is None:
        cause = "qos_empty" if (policy in ("Interval-only", "Interval+Speed", "Joint") and not qos_set) \
            else "motion_latency"
        return dict(status="infeasible", cause=cause, ds=np.nan, f=np.nan, f_idle=np.nan, v=np.nan, J=np.nan,
                    qos_ok=np.nan)
    j, ds, f, fi, v = best
    ok = any(abs(ds - x) < 1e-9 for x in qos_set)
    status = "ok" if ok else "QoS violated"
    return dict(status=status, cause="", ds=ds, f=f, f_idle=fi, v=v, J=j, qos_ok=int(ok), L_plan=cm.L_plan(f),
                E_dyn=cm.E_dyn(f), P_mech=p_mech(v), calls_per_m=1 / ds)


POLICIES = ["Fixed", "DVFS-only", "Motion-only", "Interval-only", "Interval+Speed", "Joint"]


def models():
    out = {}
    for v in SRC:
        out[v] = fit_compute(v)
        e = out[v]["errors"]
        print(v, "kappa", round(out[v]["kappa"], 4), {k: {m: (round(x, 4) if not isinstance(x, list) else [round(y, 2) for y in x]) for m, x in d.items()} for k, d in e.items()})
        print("  params", {k: [round(x, 4) for x in b] for k, b in out[v]["params"].items()})
        cm = Compute(out[v])
        print("  f   L     L_plan  E_req  E_dyn  P_idle")
        for f in cm.clocks:
            print(f"  {f} {cm.L(f):.3f} {cm.L_plan(f):.3f}  {cm.E_req(f):.2f}  {cm.E_dyn(f):.2f}  {cm.P_idle(f):.3f}")
    out["motion"] = dict(form="P_mech(v) = (b0 + b1 v + b3 v^3) (1 + beta dT_ss), DARO", b0=MOTOR.b0, b1=MOTOR.b1,
                         b3=MOTOR.b3, thermal=dict(h=MOTOR.heat_frac, beta=MOTOR.beta, G=MOTOR.G),
                         validity="0.5-5.0 m/s", fit_error="not computable: raw lab measurements not in the repository",
                         samples={str(v): p_mech(v) for v in (0.5, 1.0, 1.5, 2.0, 3.0)})
    json.dump(out, open(RES / "enve_joint_models.json", "w"), indent=1)
    return out


def scenario_table():
    """Representative environments from the measured trajectories: per scene x window x interference the median
    oracle W (trajectory) and E (mission); mission distances 6 m and the scene's full length."""
    rows = []
    for ph in ("seqmain", "seqoffice", "seqroom"):
        D = SQ.C.load_phase(ph)
        sc = SQ.H.SCENE[ph]
        D = D[(D.vlm == "qwen3vl4b") & (D.rule == "R1_any") & np.isclose(D.ds, 0.1)]
        if ph == "seqmain":
            D = D[D.clutter == 1]
        for (w, i, mt), g in D.groupby(["window", "interference", "mission_type"]):
            for q, h in g.groupby("q"):
                rows.append(dict(scene=sc, window=w, interference=i, mission_type=mt, q=q,
                                 D=float(h.seg_len.median()), W_mean=float(h.W_mean.median()), E=float(h.E.median())))
    return pd.DataFrame(rows)


def optimise(variant="B4c", v_maxs=(1.0, 2.0), v_mins=(V_MIN, 0.1)):
    spec = json.load(open(SQ.FROZEN))
    m3 = json.load(open(RES / "obs13seq_M3_frozen.json"))
    fits = json.load(open(RES / "enve_joint_models.json"))
    env = scenario_table()
    env.to_csv(RES / "enve_joint_environments.csv", index=False)
    rows = []
    for vlm in SRC:
        cm = Compute(fits[vlm])
        for rule in ("R1_any", "R2_consec2", "R3_2of3"):
            for e in env.itertuples():
                Dq = pd.DataFrame(dict(vlm=vlm, rule=rule, q=e.q, ds=DS, W_mean=e.W_mean, E=e.E, seg_len=e.D))
                for var in (variant, "B1", "B0"):
                    rec, far = SQ.sqm_predict(spec, m3, var, e.scene, Dq)
                    for rmin, fmax in SQ.QOS:
                        qs = SQ.feasible_set(rec, far, DS, rmin, fmax)
                        for vm in v_maxs:
                          for vmin in v_mins:
                            for pol in POLICIES:
                                r = solve(cm, qs, vm, pol, vmin)
                                rows.append(dict(vlm=vlm, rule=rule, scene=e.scene, window=e.window,
                                                 interference=e.interference, mission_type=e.mission_type, q=e.q,
                                                 D=e.D, W_mean=e.W_mean, E=e.E, sqm=var, qos=f"{rmin}/{fmax}",
                                                 v_max=vm, v_min=vmin, policy=pol, feasible_set=",".join(f"{x:g}" for x in qs),
                                                 **r))
    R = pd.DataFrame(rows)
    R.to_csv(RES / "enve_joint_optimal.csv", index=False)
    # savings of Joint vs the baselines where both are QoS-valid
    K = ["vlm", "rule", "scene", "window", "interference", "mission_type", "q", "sqm", "qos", "v_max", "v_min"]
    P = R.pivot_table(index=K, columns="policy", values="J", aggfunc="first")
    St = R.pivot_table(index=K, columns="policy", values="status", aggfunc="first")
    out = []
    for b in ("Fixed", "DVFS-only", "Motion-only", "Interval-only", "Interval+Speed"):
        m = (St["Joint"] == "ok") & (St[b] == "ok")
        out.append(dict(baseline=b, n_both_ok=int(m.sum()), saving_median=float((1 - P["Joint"][m] / P[b][m]).median()),
                        saving_min=float((1 - P["Joint"][m] / P[b][m]).min()),
                        saving_max=float((1 - P["Joint"][m] / P[b][m]).max()),
                        baseline_qos_violated=int((St[b] == "QoS violated").sum()),
                        baseline_infeasible=int((St[b] == "infeasible").sum()), n=len(St)))
    O = pd.DataFrame(out)
    O.to_csv(RES / "enve_joint_savings.csv", index=False)
    print(O.round(3).to_string(index=False))
    print(R[R.policy == "Joint"].groupby(["sqm", "v_min"]).cause.value_counts())
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["models", "optimise"])
    a = ap.parse_args()
    {"models": models, "optimise": optimise}[a.step]()


# ------------------------------------------------------------------------------------------------ policy replay
def replay_policies(phases=("seqoffice2", "seqroom2"), inputs=("oracle", "modeB_primary"), v_max=2.0, v_min=V_MIN):
    """Each test mission (new layouts; full and unified 6 m) picks its configuration from pre-mission information
    only (SQM inputs = oracle or Mode B estimates; perception parameters = scene history); the realised semantic QoS
    at the chosen ds comes from the mission's cached VLM outputs (all sampling phases), energy from the models."""
    spec = json.load(open(SQ.FROZEN))
    m3 = json.load(open(RES / "obs13seq_M3_frozen.json"))
    fits = json.load(open(RES / "enve_joint_models.json"))
    V = pd.read_csv(RES / "obs13seq_sqm_validation_pred.csv")
    rows = []
    for (ph, inp, var, vlm, rule, mt, traj, q), g in V[V.phase.isin(phases) & V.inputs.isin(inputs)
                                                     & V.variant.isin(["B4c", "B1", "B0"])].groupby(
            ["phase", "inputs", "variant", "vlm", "rule", "mission_type", "traj", "q"]):
        cm = Compute(fits[vlm])
        for seg, h in g.groupby("seg_start"):
            h = h.sort_values("ds")
            for rmin, fmax in SQ.QOS:
                qs = [float(d) for d, r_, f_ in zip(h.ds, h.rec_p, h.far_p) if r_ >= rmin and f_ <= fmax]
                obs = {float(d): (r_, f_, m_) for d, r_, f_, m_ in zip(h.ds, h.recall, h.mission_far, h.mission)}
                for pol in POLICIES:
                    r = solve(cm, qs, v_max, pol, v_min)
                    real = obs.get(r["ds"]) if r["status"] != "infeasible" else None
                    rows.append(dict(phase=ph, scene=h.scene.iloc[0], inputs=inp, sqm=var, vlm=vlm, rule=rule,
                                     mission_type=mt, traj=traj, q=q, seg_start=seg, window=h.window.iloc[0],
                                     interference=h.interference.iloc[0], qos=f"{rmin}/{fmax}", policy=pol, **r,
                                     real_recall=real[0] if real else np.nan, real_far=real[1] if real else np.nan,
                                     real_success=real[2] if real else np.nan,
                                     real_qos_ok=int((np.isnan(real[0]) or real[0] >= rmin) and real[1] <= fmax) if real else np.nan,  # no event: recall vacuous
                                     obs_feasible_any=int(any((np.isnan(o[0]) or o[0] >= rmin) and o[1] <= fmax for o in obs.values()))))
    R = pd.DataFrame(rows)
    R.to_csv(RES / "enve_joint_policy_replay.csv", index=False)
    return R

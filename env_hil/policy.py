"""Closed-loop use of the joint GPU-clock / speed policies (methods/: EnVE, Oracle, joint baselines).

At the start of the run and after every answer, the robot heads for its next decision node; the policy
then picks the DVFS point and cruise speed for that segment from the event
    w = (N_vis, N_txt) of the node's input (scenario `workload`, else camera.res / n_img, vlm.n_txt),
    n_act = the output length until the final action: vlm.n_act (auto: the answer protocol's default), or with
            policy.n_out = online the policy.q_out-quantile of the lengths the VLM actually generated so far in
            the run (observe(); vlm.n_act until 3 are seen). Latency / energy for any length: methods.problem,
    D_safe = the node's (else config D_safe),
    D = policy.D_seg, or with D_seg <= 0 the route length from this trigger to the next one (map known)
The VLM backend switches to the point (idle power follows it), and the robot cruises at v until the next
decision (corner / aisle / goal limits still apply). policy.name = none keeps config speed and vlm.cpu/gpu.
The constraint defaults to `braking`, the stop rule the robot actually uses (env_hil.robot), with the
reaction time t_act + one camera period + one control period (sampling of the trigger and of the brake
rule), plus policy.l_net, the network round trip of a remote VLM (frames up, answer down), which comes on top
of the profiled board latency. For back-to-back decisions the policy plans with the distance actually left to the boundary.
"""
from functools import lru_cache

import numpy as np

from methods.enve import EnVE, Oracle, Profile
from methods.joint_baselines import BASELINES
from methods.problem import Event, Robot
from utils.vlm_data import Safety, load

POLICIES = {B.name: B for B in BASELINES} | {"EnVE": EnVE, "Oracle": Oracle}


@lru_cache(maxsize=None)
def _profile(cpu, q, nact):
    _, agg, _ = load(safety=Safety(q=q))
    return Profile(agg, cpu, nact)


class ClosedLoopPolicy:
    def __init__(self, cfg):
        pc, rb, v = cfg["policy"], cfg["robot"], cfg["vlm"]
        name = pc["name"]
        if name not in POLICIES:
            raise SystemExit(f"unknown policy {name!r}; have none, {', '.join(POLICIES)}")
        from env_hil.vlm import resolve_tokens
        _, _, n_act = resolve_tokens(v)
        self.prof = _profile(int(pc["cpu"]), float(pc["q"]), (n_act,))
        # reaction time: actuation delay + sampling (query at the next camera frame, brake decision at the
        # next control tick)
        # + the network round trip when the VLM runs on the board over the network (policy.l_net, measured)
        t_react = (float(rb["t_act"]) + 1 / float(cfg["camera"]["hz"]) + 1 / float(cfg["rates"]["control_hz"])
                   + float(pc.get("l_net", 0.0)))
        self.robot = Robot(mech=tuple(rb["mech"]), v_min=float(pc["v_min"]), v_max=float(pc["v_max"]),
                           v_nom=float(cfg["speed"]), constraint=pc["constraint"], a=float(rb["a_max"]),
                           t_act=t_react, margin=float(rb["margin"]))
        self.pol = POLICIES[name](self.prof, self.robot)
        self.name, self.cfg = name, cfg
        self.n_act0 = self.n_act = n_act
        self.n_out_mode, self.q_out = str(pc.get("n_out", "config")), float(pc.get("q_out", 0.9))
        self.seen = []                                   # output lengths generated so far
        self.D_safe, self.D_seg = float(cfg["D_safe"]), float(pc["D_seg"])
        self._seg = {}

    def observe(self, n_out):
        """Output length of the last answer (tokens actually generated); online mode replans with them."""
        if n_out is None or not np.isfinite(n_out):
            return
        self.seen.append(int(n_out))
        if self.n_out_mode == "online" and len(self.seen) >= 3:
            self.n_act = max(1, int(np.ceil(np.quantile(self.seen, self.q_out))))

    def event(self, scn, node, D_avail=None):
        res, n_img, n_txt = scn.workload_of(node, self.cfg)
        inp = f"{res}x{res * 3 // 4} x{n_img} t{n_txt}"
        if inp not in self.prof.inputs.index:
            raise SystemExit(f"workload {inp} of {scn.name}/{node.id} not profiled; have {list(self.prof.inputs.index)}")
        r = self.prof.inputs.loc[inp]
        Ds = scn.D_of(node, self.D_safe)
        if D_avail is not None:
            Ds = max(min(Ds, D_avail), 0.5)
        if scn.key not in self._seg:
            self._seg[scn.key] = scn.segments(self.D_safe)
        D = self._seg[scn.key].get(node.id, self.D_seg) if self.D_seg <= 0 else self.D_seg
        return Event(inp, int(r.n_vis), int(r.n_txt), self.n_act, Ds, max(D, Ds), float(node.v_max))

    def decide(self, scn, node, D_avail=None):
        """((cpu, gpu), v) for the segment towards `node`; D_avail: decision distance actually left when the
        robot is already past the node's trigger point (back-to-back decisions)."""
        return self.pol.decide(self.event(scn, node, D_avail))


def make(cfg):
    name = cfg.get("policy", {}).get("name", "none")
    return None if name in (None, "none") else ClosedLoopPolicy(cfg)

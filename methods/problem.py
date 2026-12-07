"""Joint GPU-frequency / speed problem of EnVE (paper eq. optimization_problem).

Navigation event i: VLM workload w_i = (N_vis, N_txt, N_out), safe decision distance D_safe, segment length D.
N_out (Event.n_act) is the number of output tokens until the answer's final action: it depends on the answer
protocol (env_hil.scenario.PROTOCOLS: direct ~1-2 words, reason / json ~15-30, cot ~30-90 tokens) and is
planned with a quantile of the lengths actually generated (env_hil.policy). Latency and request energy:
    L(f, w)     = TTFT(f, N_vis, N_txt) + (N_out - 1) t_tok(f, N_vis, N_txt)
    E_req(f, w) = E_pre(f, N_vis, N_txt) + (N_out - 1) e_tok(f, N_vis, N_txt)
both measured after 1 / 8 / 16 / 32 tokens (data/vlm_matrix.csv) and interpolated / extrapolated linearly in
N_out between and beyond them (utils.vlm_data.at_tokens), so long reasoning outputs cost their decode time
and energy in the speed constraint and the objective.
Decision: GPU clock of the request f, idle clock f_idle (CPU clock fixed) and speed v. Objective: energy per
metre over the segment, a late answer or an overlong request turning into a stop at the boundary (below)

    J(f, f_idle, v) = [E_comp(f, f_idle, w, v) + E_mech(v)] / D
    no stop iff  v L(f, w) <= D_safe  and  v L(f, w) <= D,   f, f_idle in F_GPU,   v_min <= v <= v_max

Segment model. The VLM is triggered D_safe before the decision boundary; the board runs the request
(latency L, energy E_req) and idles for the rest of the segment at the gap power P_gap: P_idle(f) for a
single-clock policy, or P_idle(f_idle) of a separate idle clock (EnVE: the lowest-power clock; the GPU clock
switches in milliseconds); the motors draw P_mech(v), the DARO motor model (methods/loco.py: c3 v^3 + c1 v + c0
times a steady-state winding thermal factor). The robot stops at the boundary and waits when
    - the answer is late (v L > D_safe; wait L - D_safe / v), or
    - the request outlasts the segment (one request at a time, the next one cannot start: wait L - D / v),
whichever is longer; a stop also costs the braking / re-acceleration time v / a (motors at P_mech(0)) and the
DARO acceleration-term energy of the two ramps (2 ramp_extra(0, v)):
    T      = D / v + wait,           wait = max(0, L - D_safe / v, L - D / v) (+ v / a if > 0)
    E_comp = E_req + P_gap (T - L)
    E_mech = P_mech(v) D / v + P_mech(0) wait + [wait > 0] 2 ramp_extra(0, v)
With no wait, J(v) = E_req / D - P_gap L / D + (P_gap + P_mech(v)) / v is unimodal in v; without the thermal
factor v° = ((P_gap + c0) / (2 c3))^(1/3) in closed form, with it v° is found numerically
(DaroMotor.best_speed). For a given f the best no-stop speed is v° clipped to
[v_min, min(v_max, v_cap(L(f)), D / L(f))]. A planned stop can be cheaper than crawling (the stop-and-look
trade-off), so methods.enve.solve compares, per clock, the best no-stop speed with every stop speed on a grid and
takes the lowest J (energy first, not feasibility first).

constraint="paper" uses v L <= D_safe as written; "braking" uses the stop-within-D_safe model of
utils.vlm_data.Safety (v (L + t_act) + v^2 / 2a + margin <= D_safe) for the speed cap.
"""
from dataclasses import dataclass

import numpy as np

from methods.loco import DaroMotor
from utils.vlm_data import Safety


@dataclass(frozen=True)
class Event:
    inp: str            # measured input name, e.g. "448x336 x1 t32"
    n_vis: int          # visual tokens N_vis
    n_txt: int          # text tokens N_txt
    n_act: int          # N_out: output tokens until the final action (any count; see the module doc)
    D_safe: float       # [m]
    D: float            # segment length [m]
    v_max: float = float("inf")   # local speed limit on this segment (slow zone / site rule), on top of Robot.v_max


@dataclass(frozen=True)
class Robot:
    mech: tuple = (0.10893, 1.14005, 1.1625)     # c3, c1, c0 of the DARO motor model (methods/loco.py)
    v_min: float = 0.5
    v_max: float = 3.0
    v_nom: float = 1.0                           # fixed cruise speed of the speed-unaware baselines
    constraint: str = "paper"                    # paper | braking
    a: float = 2.0                               # deceleration / acceleration [m/s^2]
    t_act: float = 0.05
    margin: float = 0.5

    @property
    def motor(self):
        return DaroMotor.from_mech(self.mech)

    def p_mech(self, v):
        return float(self.motor.p(v))

    def v_cap(self, L, D_safe, D=float("inf")):
        """Largest speed with the answer in time for latency L and the request done within the segment D
        (may be < v_min: then the robot has to stop)."""
        rate = D / max(L, 1e-9)
        if self.constraint == "paper":
            return min(D_safe / max(L, 1e-9), rate)
        return min(float(Safety(D=D_safe, a=self.a, t_act=self.t_act, margin=self.margin).v_star(L)), rate)

    def v_unc(self, p_gap):
        """Unconstrained optimum of J(v) for board gap power p_gap."""
        return self.motor.best_speed(p_gap)

    def best_v(self, L, p_gap, D_safe, v_lim=float("inf"), D=float("inf")):
        """Best no-stop speed for a clock with latency L / gap power p_gap under the local limit v_lim and
        segment length D; flag: a no-stop speed >= v_min exists."""
        vmin = min(self.v_min, v_lim)
        cap = min(self.v_max, v_lim, self.v_cap(L, D_safe, D))
        if cap < vmin:
            return vmin, False
        return float(np.clip(self.v_unc(p_gap), vmin, cap)), True

    def wait(self, L, v, D_safe, D=float("inf")):
        """Standstill at the boundary: late answer, or the request still running when the segment ends."""
        if self.constraint == "paper":
            w = L - D_safe / v
        else:
            # braking: the robot must start braking at D_safe - stop distance; it waits there for the answer
            s_brake = D_safe - (v * self.t_act + v ** 2 / (2 * self.a) + self.margin)
            w = L - max(s_brake, 0.0) / v
        return max(0.0, w, L - D / v)

    def segment(self, L, E_req, p_gap, v, ev):
        """Energy terms of one segment; J [J/m]. p_gap: board power between requests (idle clock).
        A stop also loses v / a of braking + re-acceleration and costs the DARO ramp energy."""
        w = self.wait(L, v, ev.D_safe, ev.D)
        stop = w > 0
        if stop:
            w += v / self.a
        t_move = ev.D / v
        T = t_move + w
        e_comp = E_req + p_gap * max(T - L, 0.0)
        e_mech = self.p_mech(v) * t_move + self.p_mech(0.0) * w + (2 * float(self.motor.ramp_extra(0.0, v))
                                                                  if stop else 0.0)
        return dict(J=(e_comp + e_mech) / ev.D, J_comp=e_comp / ev.D, J_mech=e_mech / ev.D, wait=w, T=T,
                    stop=stop)

    def J(self, L, E_req, p_gap, v, ev):
        return self.segment(L, E_req, p_gap, v, ev)["J"]

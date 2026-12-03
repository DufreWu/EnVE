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
Decision: GPU clock f (CPU clock fixed) and speed v. Objective: energy per metre over the segment

    J(f, v) = [E_comp(f, w, v) + E_mech(v)] / D
    s.t.     v L(f, w) <= D_safe,   f in F_GPU,   v_min <= v <= v_max

Segment model. The VLM is triggered D_safe before the decision boundary; the board runs the request
(latency L, energy E_req) and idles at P_idle(f) for the rest of the segment; the motors draw
P_mech(v) = c3 v^3 + c1 v + c0. If the answer is late (v L > D_safe) the robot stops at the boundary and
waits L - D_safe / v (board idle, motors at P_mech(0) = c0):
    T      = D / v + wait,           wait = max(0, L - D_safe / v)
    E_comp = E_req + P_idle (T - L)
    E_mech = P_mech(v) D / v + c0 wait
With no wait, J is convex in v:
    J(v) = E_req / D - P_idle L / D + c1 + (P_idle + c0) / v + c3 v^2
    v°   = ((P_idle + c0) / (2 c3))^(1/3)
so for a given f the optimal speed is v° clipped to [v_min, min(v_max, D_safe / L(f))] and the joint
problem is solved exactly by enumerating F_GPU (methods.enve). If no (f, v) meets the constraint, the
stop is unavoidable and (f, v) minimising J with the wait is taken (grid over v).

constraint="paper" uses v L <= D_safe as written; "braking" uses the stop-within-D_safe model of
utils.vlm_data.Safety (v (L + t_act) + v^2 / 2a + margin <= D_safe) for the speed cap.
"""
from dataclasses import dataclass

import numpy as np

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
    mech: tuple = (0.10893, 1.14005, 1.1625)     # c3, c1, c0 (exps/mech_energy.py)
    v_min: float = 0.5
    v_max: float = 3.0
    v_nom: float = 1.0                           # fixed cruise speed of the speed-unaware baselines
    constraint: str = "paper"                    # paper | braking
    a: float = 2.0                               # deceleration / acceleration [m/s^2]
    t_act: float = 0.05
    margin: float = 0.5

    def p_mech(self, v):
        c3, c1, c0 = self.mech
        return c3 * v ** 3 + c1 * v + c0

    def v_cap(self, L, D_safe):
        """Largest speed with the answer in time for latency L (may be < v_min: then nothing is safe)."""
        if self.constraint == "paper":
            return D_safe / max(L, 1e-9)
        return float(Safety(D=D_safe, a=self.a, t_act=self.t_act, margin=self.margin).v_star(L))

    def v_unc(self, p_idle):
        """Unconstrained optimum of J(v) for idle power p_idle."""
        c3, _, c0 = self.mech
        return ((p_idle + c0) / (2 * c3)) ** (1 / 3)

    def best_v(self, L, p_idle, D_safe, v_lim=float("inf")):
        """Optimal speed for a clock with latency L / idle power p_idle under the local limit v_lim;
        feasible flag."""
        vmin = min(self.v_min, v_lim)
        cap = min(self.v_max, v_lim, self.v_cap(L, D_safe))
        if cap < vmin:
            return vmin, False
        return float(np.clip(self.v_unc(p_idle), vmin, cap)), True


    def wait(self, L, v, D_safe):
        if self.constraint == "paper":
            return max(0.0, L - D_safe / v)
        # braking: the robot must start braking at D_safe - stop distance; it waits there for the answer
        s_brake = D_safe - (v * self.t_act + v ** 2 / (2 * self.a) + self.margin)
        return max(0.0, L - max(s_brake, 0.0) / v)

    def segment(self, L, E_req, p_idle, v, ev):
        """Energy terms of one segment; J [J/m]. A stop also loses v / a of braking + re-acceleration."""
        w = self.wait(L, v, ev.D_safe)
        if w > 0:
            w += v / self.a
        t_move = ev.D / v
        T = t_move + w
        e_comp = E_req + p_idle * max(T - L, 0.0)
        e_mech = self.p_mech(v) * t_move + self.mech[2] * w
        return dict(J=(e_comp + e_mech) / ev.D, J_comp=e_comp / ev.D, J_mech=e_mech / ev.D, wait=w, T=T,
                    stop=w > 0)

    def J(self, L, E_req, p_idle, v, ev):
        return self.segment(L, E_req, p_idle, v, ev)["J"]

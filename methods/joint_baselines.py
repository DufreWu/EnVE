"""Baselines for the joint GPU-frequency / speed problem (methods.problem). Each decides (cpu, gpu), v
for one navigation event from the measured profile (methods.enve.Profile), CPU clock fixed. Single-clock
policies: the board idles at the request clock (idle_gpu = None).

    (every speed also respects the event's local limit ev.v_max)
    Gov-Fixed       stock governors (schedutil / nvhost_podgov), fixed cruise speed v_nom
    Max-Fixed       highest GPU clock, v_nom
    Max-Adaptive    highest GPU clock, speed optimised for it with EnVE's solver (motion-aware, no DVFS: a planned
                    stop at the boundary is chosen when it is cheaper than crawling; single clock)
    DVFS-Fixed      v_nom, latency-aware DVFS: lowest-J GPU clock that meets v_nom L <= D_safe
                    (computation-only DVFS; highest clock if none does)
    Decoupled       speed first, clock second: v = argmin E_mech / D = argmin P_mech(v) / v (DARO model, numeric; clipped), then
                    DVFS-Fixed at that speed; if no clock meets it, the fastest clock and v lowered to
                    its cap
"""
from methods.enve import Profile, solve  # noqa: F401
from methods.problem import Robot  # noqa: F401


class _Base:
    idle_gpu = None

    def __init__(self, prof, robot):
        self.prof, self.robot = prof, robot

    def L(self, f, ev):
        return self.prof.L(f, ev.inp, ev.n_act)

    def E(self, f, ev):
        return self.prof.E(f, ev.inp, ev.n_act)

    def dvfs_at(self, ev, v):
        """Lowest-J clock meeting the deadline at speed v; None if none does."""
        p, rb = self.prof, self.robot
        ok = [f for f in p.gpus if v <= rb.v_cap(self.L(f, ev), ev.D_safe, ev.D)]
        if not ok:
            return None
        return min(ok, key=lambda f: rb.J(self.L(f, ev), self.E(f, ev), p.p_idle[f], v, ev))


class GovFixed(_Base):
    name = "Gov-Fixed"

    def decide(self, ev):
        return (0, 0), min(self.robot.v_nom, ev.v_max)


class MaxFixed(_Base):
    name = "Max-Fixed"

    def decide(self, ev):
        return self.prof.point(max(self.prof.gpus)), min(self.robot.v_nom, ev.v_max)


class MaxAdaptive(_Base):
    name = "Max-Adaptive"

    def decide(self, ev):
        f = max(self.prof.gpus)
        _, v, _, _ = solve(ev, [f], lambda g: (self.L(g, ev), self.E(g, ev)), self.prof.p_idle, self.robot)
        return self.prof.point(f), v


class DVFSFixed(_Base):
    name = "DVFS-Fixed"

    def decide(self, ev):
        v = min(self.robot.v_nom, ev.v_max)
        f = self.dvfs_at(ev, v)
        return self.prof.point(f if f is not None else max(self.prof.gpus)), v


class Decoupled(_Base):
    name = "Decoupled"

    def decide(self, ev):
        rb = self.robot
        v = min(max(rb.motor.best_speed(0.0), rb.v_min), rb.v_max, ev.v_max)
        f = self.dvfs_at(ev, v)
        if f is None:
            f = min(self.prof.gpus, key=lambda g: self.L(g, ev))
            v = max(min(rb.v_min, ev.v_max), min(v, rb.v_cap(self.L(f, ev), ev.D_safe, ev.D)))
        return self.prof.point(f), v


BASELINES = [GovFixed, MaxFixed, MaxAdaptive, DVFSFixed, Decoupled]

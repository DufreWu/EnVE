"""Baselines for the joint GPU-frequency / speed problem (methods.problem). Each decides (cpu, gpu), v
for one navigation event from the measured profile (methods.enve.Profile), CPU clock fixed.

    (every speed also respects the event's local limit ev.v_max)
    Gov-Fixed       stock governors (schedutil / nvhost_podgov), fixed cruise speed v_nom
    Max-Fixed       highest GPU clock, v_nom
    Max-Adaptive    highest GPU clock, speed optimised for it (motion-aware, no DVFS)
    DVFS-Fixed      v_nom, latency-aware DVFS: lowest-J GPU clock that meets v_nom L <= D_safe
                    (computation-only DVFS; highest clock if none does)
    Decoupled       speed first, clock second: v = argmin E_mech / D = (c0 / 2 c3)^(1/3) (clipped), then
                    DVFS-Fixed at that speed; if no clock meets it, the fastest clock and v lowered to
                    its cap
"""
from methods.enve import Profile  # noqa: F401
from methods.problem import Robot  # noqa: F401


class _Base:
    def __init__(self, prof, robot):
        self.prof, self.robot = prof, robot

    def L(self, f, ev):
        return self.prof.L(f, ev.inp, ev.n_act)

    def E(self, f, ev):
        return self.prof.E(f, ev.inp, ev.n_act)

    def dvfs_at(self, ev, v):
        """Lowest-J clock meeting the deadline at speed v; None if none does."""
        p, rb = self.prof, self.robot
        ok = [f for f in p.gpus if v <= rb.v_cap(self.L(f, ev), ev.D_safe)]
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
        v, _ = self.robot.best_v(self.L(f, ev), self.prof.p_idle[f], ev.D_safe, ev.v_max)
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
        c3, _, c0 = rb.mech
        v = min(max((c0 / (2 * c3)) ** (1 / 3), rb.v_min), rb.v_max, ev.v_max)
        f = self.dvfs_at(ev, v)
        if f is None:
            f = min(self.prof.gpus, key=lambda g: self.L(g, ev))
            v = max(min(rb.v_min, ev.v_max), min(v, rb.v_cap(self.L(f, ev), ev.D_safe)))
        return self.prof.point(f), v


BASELINES = [GovFixed, MaxFixed, MaxAdaptive, DVFSFixed, Decoupled]

"""Policies.

    baselines.py         DVFS-only study (speed given): map a scenario (mode, n_act, input, speed) to a (CPU, GPU) clock
    problem.py           EnVE's joint problem: events, segment energy model, latency constraint, optimal speed
    enve.py              EnVE (predicted latency / energy, exact joint solver) and the Oracle (measured values)
    joint_baselines.py   baselines for the joint problem (Gov-Fixed, Max-Fixed, Max-Adaptive, DVFS-Fixed, Decoupled)
"""
from methods.baselines import KEY, POLICIES  # noqa: F401

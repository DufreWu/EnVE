"""Basic DVFS baselines for the VLM-only, speed-given problem.

A scenario is s = (mode, n_act, inp, v). Every policy maps each scenario to one DVFS point (cpu, gpu) MHz;
(0, 0) stands for the stock governors.

All policies take the same arguments:
    F     per-(scenario, fixed DVFS point) table with columns mode, n_act, inp, v, cpu, gpu,
          feas (p95 TTA(n_act) <= budget B) and P (average power [W]); stock governor rows excluded
    scen  the scenarios to decide, as a DataFrame with columns KEY
and return {scenario tuple: (cpu, gpu)}.

    MaxPerf       CPU/GPU at the highest clocks
    Governor      stock schedutil (CPU) + nvhost_podgov (GPU)
    MinCPU-MaxGPU CPU lowest, GPU highest (race-to-idle heuristic suggested by the CPU-insensitivity)
    Speed-only    knows v, not the input: one point per (mode, n_act, v), safe for every input
    Input-only    knows the input, not v: one point per (mode, n_act, x), safe for every speed
    Oracle        knows x and v, offline optimum on measured p95 (upper bound for an input+speed-aware policy)
"""
KEY = ["mode", "n_act", "inp", "v"]
GOVERNOR = (0, 0)


def _scenarios(scen):
    return [tuple(s) for s in scen[KEY].values]


def _const(scen, point):
    return {s: point for s in _scenarios(scen)}


def pick_group(F, level):
    """One DVFS point per group of scenarios: feasible for all of them, minimum total power.
    If no point is feasible for all, take the one feasible for most (then cheapest)."""
    out = {}
    for k, d in F.groupby(level):
        s = d.groupby(["cpu", "gpu"]).agg(nf=("feas", "sum"), P=("P", "sum"))
        out[k] = s.sort_values(["nf", "P"], ascending=[False, True]).index[0]
    return out


def max_perf(F, scen):
    return _const(scen, (F.cpu.max(), F.gpu.max()))


def governor(F, scen):
    return _const(scen, GOVERNOR)


def min_cpu_max_gpu(F, scen):
    return _const(scen, (F.cpu.min(), F.gpu.max()))


def speed_only(F, scen):
    sp = pick_group(F, ["mode", "n_act", "v"])
    return {s: sp[(s[0], s[1], s[3])] for s in _scenarios(scen)}


def input_only(F, scen):
    ip = pick_group(F, ["mode", "n_act", "inp"])
    return {s: ip[(s[0], s[1], s[2])] for s in _scenarios(scen)}


def oracle(F, scen):
    best = F[F.feas].sort_values("P").groupby(KEY).head(1).set_index(KEY)
    return {k: (int(r.cpu), int(r.gpu)) for k, r in best.iterrows()}


POLICIES = {
    "MaxPerf": max_perf,
    "Governor": governor,
    "MinCPU-MaxGPU": min_cpu_max_gpu,
    "Speed-only": speed_only,
    "Input-only": input_only,
    "Oracle": oracle,
}

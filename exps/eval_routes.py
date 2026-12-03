"""Summary of the closed-loop policy comparison on the generated long routes.

Input: results/routes_policies.csv from
    python env_hil/gen_routes.py --n 20
    python env_hil/run_case.py --routes --sweep policy.name --out results/routes_policies.csv
Per policy: energy per metre J [J/m] (mean over routes), saving vs Gov-Fixed [%] (mean / min over routes),
saving vs Max-Adaptive [%], routes where it beats Max-Adaptive, mean speed, trip time, routes with a stop for
a late answer [%], task success / collisions.
Outputs: results/routes_summary.csv, paper/tables/routes.tex
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.paths import PAPER, RESULTS  # noqa: E402

ORDER = ["Gov-Fixed", "Max-Fixed", "Max-Adaptive", "DVFS-Fixed", "Decoupled", "EnVE", "Oracle"]

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--csv", default=str(RESULTS / "routes_policies.csv"))
p.add_argument("--paper", default=str(PAPER))
a = p.parse_args()

R = pd.read_csv(a.csv).rename(columns={"policy.name": "policy"})
names = [n for n in ORDER if n in set(R.policy)]
J = R.pivot_table(index="scenario", columns="policy", values="J_per_m")
for ref, col in (("Gov-Fixed", "save"), ("Max-Adaptive", "vs_ma")):
    R[col] = 100 * (1 - R.J_per_m / R.scenario.map(J[ref]))
R["beats_ma"] = R.J_per_m < R.scenario.map(J["Max-Adaptive"])
S = R.groupby("policy").agg(
    J=("J_per_m", "mean"), save=("save", "mean"), save_min=("save", "min"), vs_ma=("vs_ma", "mean"),
    beats_ma=("beats_ma", "sum"), v=("v", "mean"), T=("T", "mean"), stops=("braked", "mean"),
    success=("outcome", lambda o: (o == "success").mean()), collision=("outcome", lambda o: (o == "collision").mean()),
).reindex(names)
S["stops"] *= 100
n_routes = R.scenario.nunique()
info = R.drop_duplicates("scenario")
print(f"{n_routes} routes, {info.n_query.sum()} decisions in total "
      f"({info.n_query.min()}-{info.n_query.max()} per route), {info.dist.mean():.0f} m per route on average")
print(S.round(2).to_string())
RESULTS.mkdir(exist_ok=True)
S.reset_index().to_csv(RESULTS / "routes_summary.csv", index=False)

L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
     r"Policy & $J$ [J/m] & Saving [\%] & vs.\ Max-Adaptive [\%] & $\bar v$ [m/s] & Stops [\%] \\", r"\midrule"]
for nm in names:
    r = S.loc[nm]
    if nm == "EnVE":
        L.append(r"\midrule")
    L.append(f"{nm} & {r.J:.2f} & {r.save:.1f} & {r.vs_ma:.1f} & {r.v:.2f} & {r.stops:.0f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
out = Path(a.paper) / "tables"
out.mkdir(parents=True, exist_ok=True)
(out / "routes.tex").write_text("\n".join(L) + "\n")
print("wrote", RESULTS / "routes_summary.csv", out / "routes.tex")

"""Run parameterised scenarios in the closed loop (all scenarios share this program).

Environment parameters live in env_hil/config.yaml (section 2.3); change them with --set and sweep
them with --sweep. Every swept point reloads the scenario (geometry follows corridor_width and D_safe)
and the VLM backend (latency follows camera.res / camera.n_img / DVFS).

Examples:
  python env_hil/run_case.py --list
  python env_hil/run_case.py --scenario t_junction
  python env_hil/run_case.py --all --plot results/hil_scenarios.pdf
  python env_hil/run_case.py --scenario cross --set speed=2 vlm.gpu=306
  python env_hil/run_case.py --all --sweep D_safe speed=0.5:3:0.5 --out results/hil_sweep.csv
  python env_hil/run_case.py --scenario warehouse --sweep camera.res camera.n_img
  python env_hil/run_case.py --scenario semantic_corridor --camera cam.png --set camera.res=672
  python env_hil/run_case.py --scenario cross --realtime                    # wall-clock paced, RTF 1
  python env_hil/run_case.py --all --set vlm.backend=local      # local VLM answers, Jetson trace timing
  python env_hil/run_case.py --all --set policy.name=EnVE       # EnVE picks GPU clock + speed per decision
  python env_hil/run_case.py --all --sweep policy.name D_safe=4,8,15   # all policies (config sweep_defaults)
  sudo -E python env_hil/run_case.py --scenario cross --realtime --set vlm.backend=jetson
  python env_hil/run_case.py --scenario minimal_10 --realtime --set vlm.backend=remote vlm.url=http://JETSON:8765
  ~/miniconda3/envs/env_isaacsim/bin/python env_hil/run_case.py --routes 'office_*' --show isaac --headless \
      --sweep policy.name --out results/isaac_office.csv     # batch HIL, Isaac renders the camera, no GUI
  ~/miniconda3/envs/env_isaacsim/bin/python env_hil/run_case.py --scenario cross --show isaac   # live in Isaac Sim
"""
import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env_hil import config as C  # noqa: E402
from env_hil.camera import render  # noqa: E402
from env_hil.policy import make as make_policy  # noqa: E402
from env_hil.scenario import Scenario  # noqa: E402
from env_hil.sim import run_episode  # noqa: E402
from env_hil.vlm import resolve_tokens  # noqa: E402
from env_hil.vlm import JetsonVLM, LocalVLM, RemoteVLM, TraceVLM  # noqa: E402

_VLMS = {}


def get_vlm(cfg):
    v, cam = cfg["vlm"], cfg["camera"]
    protocol, max_new, n_act = resolve_tokens(v)
    v = dict(v, n_act=n_act)
    key = (v["backend"], v["cpu"], v["gpu"], C.image_size(cfg), cam["n_img"], v["n_act"], v["n_txt"], v["p_wrong"])
    if key not in _VLMS:
        if v["backend"] == "trace":
            _VLMS[key] = TraceVLM(v["cpu"], v["gpu"], C.image_size(cfg), cam["n_img"], v["n_txt"], v["n_act"],
                                  seed=v["seed"], p_wrong=v["p_wrong"])
        elif v["backend"] == "local":
            shared = next((o for o in _VLMS.values() if isinstance(o, LocalVLM)), None)
            _VLMS[key] = LocalVLM(v["cpu"], v["gpu"], C.image_size(cfg), cam["n_img"], v["n_txt"], v["n_act"],
                                  seed=v["seed"], model=v["local_model"], device=v["local_device"],
                                  shared=shared)
        elif v["backend"] == "remote":
            _VLMS[key] = RemoteVLM(v["url"], v["cpu"], v["gpu"], C.image_size(cfg), cam["n_img"], v["n_act"],
                                   timeout=v.get("timeout", 60))
        else:
            for o in list(_VLMS.values()):          # one model on the board at a time
                o.close()
            _VLMS.clear()
            _VLMS[key] = JetsonVLM(v["cpu"], v["gpu"], C.image_size(cfg), cam["n_img"], v["n_act"])
    _VLMS[key].set_protocol(protocol, max_new)
    return _VLMS[key]


def row(ep, point):
    acc = np.mean([q.answer == q.truth for q in ep.queries]) if ep.queries else np.nan
    gpus = "/".join(str(q.point[1]) for q in ep.queries if q.point)
    return dict(scenario=ep.scenario, **point, outcome=ep.outcome, v=ep.v, gpu=gpus, goal=ep.goal, n_query=len(ep.queries), acc=acc,
                answers="/".join(str(q.answer) for q in ep.queries), truth="/".join(str(q.truth) for q in ep.queries),
                vlm_text=" | ".join(q.text for q in ep.queries), L=ep.latency, braked=ep.braked,
                n_out=np.mean([q.meta.get("n_out", np.nan) for q in ep.queries]) if ep.queries else np.nan,
                valid=np.mean([bool(q.meta.get("valid", True)) for q in ep.queries]) if ep.queries else np.nan,
                n_retry=ep.n_retry, n_recover=ep.n_recover,
                n_brake=ep.n_brake, t_stop=ep.t_stop,
                L_board=np.nanmean([q.meta.get("board_s", np.nan) for q in ep.queries]) if ep.queries else np.nan,
                L_net=np.nanmean([q.meta.get("overhead_s", np.nan) for q in ep.queries]) if ep.queries else np.nan,
                T=ep.t_total, dist=ep.dist, E_req=ep.e_req, E_idle=ep.e_idle, E_mech=ep.e_mech,
                E_tot=ep.e_total, J_per_m=ep.j_per_m, min_gap=ep.min_gap, min_clear=ep.min_clear, rtf=ep.rtf)


def geom(scn, c):
    """D_safe / corridor width actually used (generated routes carry their own)."""
    ds = [n.D_safe for n, *_ in scn.boundaries(c["D_safe"]) if n.D_safe is not None]
    w = scn.cfg.get("generator", {}).get("corridor_width", c["corridor_width"])
    d = f"D_safe={min(ds):.1f}-{max(ds):.1f} m" if ds else f"D_safe={c['D_safe']} m"
    return f"{d}, w={w} m"


def pol_name(c):
    n = c.get("policy", {}).get("name", "none")
    return None if n in (None, "none") else n


def draw_map(ax, scn, D_safe, ep=None):
    from matplotlib.patches import Rectangle

    x0, y0 = scn.x0 + 0.5, scn.y0 + 0.5
    x1, y1 = scn.x0 + scn.grid.shape[1] * 0.1 - 0.5, scn.y0 + scn.grid.shape[0] * 0.1 - 0.5
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#E5E7EB", ec="none"))
    for fx0, fy0, fx1, fy1 in scn.free:
        ax.add_patch(Rectangle((fx0, fy0), fx1 - fx0, fy1 - fy0, fc="white", ec="none"))
    for p0, p1, _ in scn.walls():
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#64748B", lw=1.8, solid_capstyle="projecting")
    for o in scn.objects:
        ox0, oy0, ox1, oy1 = o.rect
        ax.add_patch(Rectangle((ox0, oy0), ox1 - ox0, oy1 - oy0, fc=o.color, ec="none",
                               alpha=.55 if o.z[0] > 0 else 1))
        if o.text:
            ax.text((ox0 + ox1) / 2, oy1 + 0.15, o.text, ha="center", va="bottom", fontsize=8, color=o.color)
    for g in scn.goals():
        r = scn.route_to(g)
        ax.plot(*r.pts.T, color="#94A3B8", lw=0.8, ls=":")
        ax.text(*r.pts[-1], g, fontsize=7, color="#64748B", ha="center", va="center")
    route = scn.route_to()
    for n, sb, st in scn.boundaries(D_safe):
        for s_, col in ((sb, "#B91C1C"), (st, "#1D4ED8")):
            a, b = scn.cross_segment(route.pos(s_)[0], route.heading(s_))
            ax.plot([a[0], b[0]], [a[1], b[1]], color=col, ls="--", lw=1.2)
    if ep is not None:
        ax.plot(ep.traj["x"], ep.traj["y"], color="#2F7A55", lw=2)
    ax.add_patch(Rectangle(tuple(scn.start - 0.3), 0.6, 0.6, fc="#527A9A", ec="none"))
    ax.set(aspect="equal", xlim=(x0, x1), ylim=(y0, y1), xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set_visible(False)


def plot(eps, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils import plot_style

    plot_style.apply()
    n = len(eps)
    fig, ax = plt.subplots(2, n, figsize=(4.2 * n, 8), gridspec_kw=dict(height_ratios=[2.4, 1]), squeeze=False)
    for i, (ep, scn, cfg) in enumerate(eps):
        draw_map(ax[0, i], scn, cfg["D_safe"], ep)
        ax[0, i].set_title(f"{scn.name}\n{scn.instruction}", fontsize=13)
        a, tr = ax[1, i], ep.traj
        a.plot(tr["t"], tr["v"], color="k", lw=1.6)
        for t0, t1, ans in tr["q"]:
            a.axvspan(t0, min(t1, tr["t"][-1]), color="tab:orange", alpha=.3, lw=0)
            a.text((t0 + t1) / 2, ep.v * 1.22, str(ans), ha="center", fontsize=9)
        a.set(xlabel="time [s]", ylim=(0, ep.v * 1.35))
        a.set_title(f"{ep.outcome}: {ep.j_per_m:.1f} J/m", fontsize=12)
        a.grid(alpha=.3)
    ax[1, 0].set_ylabel("speed [m/s]")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print("figure:", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", default="t_junction", help="name in env_hil/scenarios/ or a YAML path")
    p.add_argument("--all", action="store_true", help="every scenario in env_hil/scenarios/")
    p.add_argument("--list", action="store_true")
    p.add_argument("--routes", nargs="?", const="route_*", default=None, metavar="GLOB",
                   help="generated routes in env_hil/scenarios/routes/ (env_hil/gen_routes.py), default all")
    p.add_argument("--config", default=str(C.DEFAULT))
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config keys")
    p.add_argument("--sweep", nargs="*", default=[], metavar="KEY[=VALUES]",
                   help="grid over config keys: KEY=1,2,3 | KEY=a:b:step | KEY (config sweep_defaults)")
    p.add_argument("--reps", type=int, default=1, help="episodes per point (trace samples other requests)")
    p.add_argument("--realtime", action="store_true", help="wall-clock paced at config rtf, VLM in parallel")
    p.add_argument("--plot", default="", help="map + speed figure of the first episode per scenario")
    p.add_argument("--camera", default="", help="save the first camera frame at the first trigger point")
    p.add_argument("--out", default="", help="CSV of all episodes")
    p.add_argument("--show", choices=["isaac"], help="live view: Isaac Sim (env_isaacsim python); "
                   "paced to the wall clock at config rtf")
    p.add_argument("--view", choices=["chase", "top", "robot"], default="chase", help="--show viewport camera")
    p.add_argument("--headless", action="store_true", help="--show without a window: batch runs, Isaac still renders "
                   "the camera frames the VLM gets")
    p.add_argument("--no-markers", action="store_true", help="--show: hide boundary / trigger lines")
    p.add_argument("--no-hold", action="store_true", help="--show: close the window after the last episode")
    a = p.parse_args()

    cfg = C.load(a.config, a.set)
    viewer = None
    if a.show == "isaac":                           # SimulationApp must start before other omni / torch imports
        from env_hil.isaac_view import InputTap, IsaacViewer
        viewer = IsaacViewer(cfg, view=a.view, headless=a.headless, markers=False if a.no_markers else None)
    names = Scenario.available() if a.all else [a.scenario]
    if a.routes:
        from env_hil.gen_routes import ROUTES
        names = [str(f) for f in sorted(ROUTES.glob(a.routes + ("" if a.routes.endswith(".yaml") else ".yaml")))]
        if not names:
            raise SystemExit(f"no routes {a.routes} in {ROUTES}; run env_hil/gen_routes.py first")
    if a.list:
        for k in Scenario.available():
            s = Scenario.load(k, cfg)
            print(f"{k:18s} {s.name:20s} decisions={len(s.decision_nodes()):d}  \"{s.instruction}\" -> {s.target}"
                  f"  ({' '.join(s.truth(n) for n, *_ in s.boundaries(cfg['D_safe']))})")
        return
    if cfg["speed"] > 2.0 or any(str(s).startswith("speed") for s in a.sweep):
        print("note: speeds above ~2 m/s are fast for most indoor robots; check the real platform's limits")

    if a.camera:
        from PIL import Image
        scn = Scenario.load(names[0], cfg)
        route = scn.route_to()
        _, _, st = scn.boundaries(cfg["D_safe"])[0]
        W, H = C.image_size(cfg)
        img = render(scn, route.pos(st)[0], route.heading(st), W, H, cfg["camera"]["fov_deg"], cfg["camera"]["height"])
        Image.fromarray(img).save(a.camera)
        print("camera frame:", a.camera)

    points = C.grid(cfg, a.sweep) if a.sweep else [({}, cfg)]
    rows, qrows, firsts = [], [], {}
    try:
        for name in names:
            for point, c in points:
                scn = Scenario.load(name, c)
                vlm = get_vlm(c)
                pol = make_policy(c)
                for rep in range(a.reps):
                    if hasattr(vlm, "rng"):         # trace samples: same sequence for every policy / point
                        vlm.rng = np.random.default_rng([int(c["vlm"]["seed"]), zlib.crc32(scn.key.encode()), rep])
                    if viewer is not None:
                        viewer.reset(scn, c)
                        ep = run_episode(scn, c, InputTap(vlm, viewer), realtime=a.realtime, viewer=viewer,
                                         pace=not a.realtime and not a.headless, policy=pol)
                        viewer.finish(ep)
                    else:
                        ep = run_episode(scn, c, vlm, realtime=a.realtime, policy=pol)
                    firsts.setdefault(name, (ep, scn, c))
                    rows.append(row(ep, point))
                    qrows += [dict(scenario=ep.scenario, **point, rep=rep, k=i, node=q.node, truth=q.truth,
                                   answer=q.answer, correct=q.answer == q.truth, exclude="/".join(q.exclude),
                                   protocol=q.meta.get("protocol"), valid=q.meta.get("valid"),
                                   n_out=q.meta.get("n_out"), latency=q.latency, energy=q.energy,
                                   gpu=q.point[1] if q.point else None, v_plan=q.v_plan, row=q.meta.get("row"),
                                   arrow=q.meta.get("arrow"),
                                   raw=q.meta.get("raw_special", q.meta.get("raw", q.text)))
                              for i, q in enumerate(ep.queries)]
                    if ep.outcome == "aborted":
                        break
                if rows and rows[-1]["outcome"] == "aborted":
                    break
            if rows and rows[-1]["outcome"] == "aborted":
                break
    finally:
        for v in _VLMS.values():
            v.close()

    R = pd.DataFrame(rows)
    Q = pd.DataFrame(qrows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    c0 = points[0][1]
    print(f"{get_vlm.__name__ and ''}VLM {c0['vlm']['backend']} {c0['vlm']['cpu']}/{c0['vlm']['gpu']} MHz, "
          f"n_act={c0['vlm']['n_act']}, {'realtime' if a.realtime else 'event'} mode")
    if len(R) == len(names):
        for (ep, scn, c), r in zip(firsts.values(), rows):
            qs = ", ".join(f"{q.answer} after {q.latency:.2f} s"
                           + (f" (GPU {q.point[1]} MHz, v {q.v_plan:.2f} m/s)" if pol_name(c) else "")
                           + (f" [VLM: {q.text!r}]" if c["vlm"]["backend"] != "trace" else "")
                           + (f" (correct: {q.truth})" if q.answer != q.truth else "") for q in ep.queries)
            print(f"[{scn.name}] \"{scn.instruction}\" " + (f"policy {pol_name(c)}, " if pol_name(c) else "")
                  + f"v={ep.v:.2f} m/s, {geom(scn, c)}:"
                  f" {qs} -> {ep.outcome} ({ep.goal}){', braked' if ep.braked else ''}")
            print(f"    {ep.dist:.1f} m in {ep.t_total:.2f} s; {ep.e_total:.1f} J = VLM {ep.e_req:.1f} + idle "
                  f"{ep.e_idle:.1f} + motors {ep.e_mech:.1f} ({ep.j_per_m:.2f} J/m); min clearance "
                  f"{ep.min_clear:.2f} m" + (f"; RTF {ep.rtf:.2f}" if a.realtime else ""))
    else:
        keys = ["scenario"] + list(points[0][0])
        g = R.groupby(keys, sort=False).agg(
            v=("v", "mean"), L=("L", "mean"), L_net=("L_net", "mean"), brake=("braked", "mean"),
            n_brake=("n_brake", "mean"), t_stop=("t_stop", "mean"), T=("T", "mean"), E_req=("E_req", "mean"),
            E_idle=("E_idle", "mean"), E_mech=("E_mech", "mean"), J_per_m=("J_per_m", "mean"),
            acc=("acc", "mean"), success=("outcome", lambda o: (o == "success").mean()),
            collision=("outcome", lambda o: (o == "collision").mean()))
        g["brake"] *= 100
        print(g.round(2).rename(columns={"brake": "brake[%]"}).to_string())
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        R.to_csv(a.out, index=False)
        qf = Path(a.out).with_name(Path(a.out).stem + "_queries.csv")
        Q.to_csv(qf, index=False)
        print("episodes:", a.out, "| queries (full VLM responses):", qf)
    if a.plot:
        plot(list(firsts.values()), a.plot)
    if viewer is not None:
        if not a.no_hold and rows[-1]["outcome"] != "aborted":
            print("Isaac Sim: close the window to exit")
            viewer.hold()
        viewer.close()


if __name__ == "__main__":
    main()

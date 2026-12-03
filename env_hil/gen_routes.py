"""One procedural scenario generator for both experiment modes (no second environment to maintain).

    Random Mode   --mode random    generic long corridor-grid routes from fixed seeds (profiles/random.yaml),
                                   10-20 VLM decision events each, for the statistics over many tasks
    Custom Mode   --mode custom    the case-study scenarios from their YAML configs: profiles/office.yaml,
                                   warehouse.yaml, hospital.yaml (or any --profile path with the same keys)
    minimal       --mode minimal   exactly 10 events (profiles/minimal.yaml) -> scenarios/minimal_10.yaml, for
                                   the first Isaac Sim <-> Jetson real-time loop

A route is a self-avoiding walk on a corridor grid (corridor width w). Every leg ends in either
    a decision junction  T (two of LEFT / RIGHT / STRAIGHT) or cross (all three); the correct branch
                         continues the route, wrong branches are short dead ends (leaf goals); a sign over the
                         junction shows the destination per branch (target on the correct one, profile `labels`)
    a plain corner       turn without a decision (no VLM query)
Each decision event gets its own
    D_safe     the straight approach to the junction: leg length - boundary - 0.5 m, clipped to the profile's
               dsafe_min..dsafe_max (short legs -> tight deadlines); the sign is in view from the trigger
    D_i        segment length: route distance from this trigger to the next one
    workload   image resolution and number of images by event class (profile `classes`); the prompt is the
               task instruction + one of the class's situation hints, filled towards the class's prompt length
               with task facts and the signs passed so far; n_txt = the measured prompt length closest to the
               real question (chars / 4)
    v_max      slow zone with probability p_slow (v_slow), else the site limit v_cap
Legibility (profile keys, optional): sign_z [z0, z1] sets the plate height (default 1.9-2.6 m); with
legibility_px the sign text must be at least that many pixels high in the query's oldest frame: res_auto raises
the event's resolution to the smallest measured one (224 / 336 / 448 / 672) that reads it at the approach's
D_safe, and D_safe is cut to the readable distance where even 672 px does not (the trigger moves closer).
Semantics: door plates are small (0.35 x 0.18 m) and never show the target's number, so the junction sign is
the only cue; env_hil.validate checks that the correct row, and only it, leads to the target.
The VLM sees the camera frames and this question, never the answer (env_hil.validate checks the prompt).

Reproducible: route s of a profile comes from sub-seeds s*1000+k, the first that reaches the event count and
passes env_hil.validate (footprint clearance, trigger / boundary order, straight approach, boundary across
the corridor, sign in view and line of sight, prompt without the answer). Each route is saved as YAML (plain
numbers, with its seed, sub-seed and the full profile config) and listed in routes/manifest.csv with a
checksum, so every baseline is run on the same files. Files: env_hil/scenarios/routes/<stem>_<seed>.yaml.

  python env_hil/gen_routes.py --mode random --n 20             # route_000..019
  python env_hil/gen_routes.py --mode custom --n 10             # office_/warehouse_/hospital_000..009
  python env_hil/gen_routes.py --mode minimal                   # scenarios/minimal_10.yaml
  python env_hil/gen_routes.py --profile my_site.yaml --n 5     # own Custom Mode config
  ~/miniconda3/envs/env_isaacsim/bin/python env_hil/gen_routes.py --mode custom --n 3 --usd   # + USD scenes
  python env_hil/run_case.py --routes 'office_*' --sweep policy.name   # every route x every policy
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env_hil import config as C  # noqa: E402
from env_hil.camera import text_height  # noqa: E402

HERE = Path(__file__).resolve().parent
SCENARIOS = HERE / "scenarios"
ROUTES = SCENARIOS / "routes"
PROFILE_DIR = HERE / "profiles"
N_TXT = (32, 128, 512)                                        # measured prompt lengths (data/vlm_matrix.csv)
DIRS = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)], float)      # E N W S; LEFT = +1, RIGHT = -1
TURN = {"LEFT": 1, "RIGHT": -1, "STRAIGHT": 0}
SIGN_Z = (1.9, 2.6)                                           # hanging direction sign: one row per branch
RES_MEASURED = (224, 336, 448, 672)                           # image widths with Jetson measurements
ARROW = {"LEFT": "← {}", "STRAIGHT": "↑ {}", "RIGHT": "{} →"}


def _labels_decoys(rng, opts, good, L, target):
    """Destination names: the correct branch shows the target, the others random decoys."""
    good_name = L.get("good", target)
    pool = [d for d in L["decoys"] if d != good_name]
    names = rng.choice(pool, size=len(opts) - 1, replace=False)
    it = iter(names)
    return {o: (good_name if o == good else str(next(it))) for o in opts}


def _labels_room_ranges(rng, opts, good, L, target):
    """Room-number ranges: the correct branch's range contains L.room, the others do not."""
    room = int(L["room"])
    a = room - int(rng.integers(0, 8))
    out, taken = {}, [(a, a + 7)]
    for o in opts:
        if o == good:
            out[o] = f"{a}-{a + 7}"
            continue
        if rng.random() < 0.3:
            out[o] = str(rng.choice([x for x in L["extras"] if x not in out.values()]))
            continue
        while True:
            fl = int(rng.choice([1, 2, 3, 4]))
            lo = fl * 100 + int(rng.integers(1, 30))
            if all(lo + 7 < t0 or lo > t1 for t0, t1 in taken):
                break
        taken.append((lo, lo + 7))
        out[o] = f"{lo}-{lo + 7}"
    return out


def _labels_rack_ranges(rng, opts, good, L, target):
    """Aisle signs with rack ranges: the correct branch is aisle L.aisle with a range holding L.rack."""
    rack = int(L["rack"])
    lo = rack - int(rng.integers(0, 7)) if rack > 1 else 1
    lo = max(lo, 1)
    dec = [f"{c}{lo:02d}-{c}{lo + 11:02d}" for c in L["others"]] + list(L["extras"])
    names = rng.choice(dec, size=len(opts) - 1, replace=False)
    it = iter(names)
    return {o: (f"{L['aisle']}{lo:02d}-{L['aisle']}{lo + 11:02d}" if o == good else str(next(it))) for o in opts}


def _labels_zones(rng, opts, good, L, target):
    """Zone signs with access rules: the correct branch is the open way (L.good)."""
    names = rng.choice(L["pool"], size=len(opts) - 1, replace=False)
    it = iter(names)
    return {o: (L["good"] if o == good else str(next(it))) for o in opts}


LABELS = {"decoys": _labels_decoys, "room_ranges": _labels_room_ranges, "rack_ranges": _labels_rack_ranges,
          "zones": _labels_zones}


def load_profile(name):
    """Scenario type: env_hil/profiles/<name>.yaml or a YAML path (Custom Mode configs)."""
    p = Path(name)
    if p.suffix != ".yaml":
        p = PROFILE_DIR / f"{name}.yaml"
    with open(p) as f:
        P = yaml.safe_load(f)
    P["_name"], P["_file"] = p.stem, str(p)
    texts = list(P.get("context") or []) + [h for c in P["classes"].values() for h in c["hints"]]
    bad = [t for t in texts if not isinstance(t, str)]
    if bad:
        raise SystemExit(f"{p}: context / hints must be plain sentences; quote these (a ': ' makes YAML read a "
                         f"mapping): {bad}")
    if P["labels"]["style"] not in LABELS:
        raise SystemExit(f"{p}: labels.style must be one of {list(LABELS)}")
    return P


def profiles():
    return sorted(f.stem for f in PROFILE_DIR.glob("*.yaml"))


def _n_txt_bucket(tok):
    """Measured prompt length (data/vlm_matrix.csv) closest to tok, in log scale."""
    return min(N_TXT, key=lambda b: abs(np.log(b) - np.log(max(tok, 1))))


def _prompt(rng, P, cls, instruction, earlier):
    """Per-event situation text for the VLM question: one of the class hints, filled towards the class's
    n_txt with task facts (profile `context`) and the texts of the signs passed so far (no actions)."""
    hint = str(rng.choice(cls["hints"]))
    budget = 4 * int(cls["n_txt"]) - len(instruction) - 90         # chars; ~4 chars / token
    parts, used = [hint], len(hint)
    if budget > used + 40:
        facts = list(P.get("context") or [])
        rng.shuffle(facts)
        for s in facts:
            if used + len(s) > budget:
                break
            parts.append(s)
            used += len(s) + 1
        mem = []
        for t in reversed(earlier):
            item = f"'{t}'"
            if used + len(item) + 30 > budget:
                break
            mem.append(item)
            used += len(item) + 2
        if mem:
            parts.append("Signs passed so far, latest first: " + "; ".join(mem) + ".")
    return " ".join(parts)


def rect(p0, p1, w):
    """Corridor rectangle along p0 -> p1 (axis aligned), w wide, extended w/2 past both ends."""
    x0, x1 = sorted((p0[0], p1[0]))
    y0, y1 = sorted((p0[1], p1[1]))
    return (x0 - w / 2, y0 - w / 2, x1 + w / 2, y1 + w / 2)


def rect_fwd(p0, p1, w, gap=0.05):
    """Check rectangle of a corridor leaving p0 towards p1: starts gap past the junction square, w/2 past p1."""
    d = (p1 - p0) / max(np.hypot(*(p1 - p0)), 1e-9)
    a = p0 + (w / 2 + gap) * d
    e = p1 + w / 2 * d
    n = np.array([-d[1], d[0]]) * w / 2
    xs, ys = [a[0] + n[0], a[0] - n[0], e[0] + n[0], e[0] - n[0]], [a[1] + n[1], a[1] - n[1], e[1] + n[1], e[1] - n[1]]
    return (min(xs), min(ys), max(xs), max(ys))


def overlap(a, b, m=0.0):
    return a[0] < b[2] + m and b[0] < a[2] + m and a[1] < b[3] + m and b[1] < a[3] + m


def r2(x):
    return [round(float(v), 3) for v in x]


def _decor(kind, p0, p1, d, w, rng, tag, avoid=()):
    """Objects along both walls of the leg p0 -> p1 (inside the corridor, away from the junction squares).
    avoid: door-plate numbers never drawn (the target's), so the plates cannot answer the task."""
    if kind is None:
        return []
    L = float(np.hypot(*(p1 - p0)))
    u, n = DIRS[d], DIRS[(d + 1) % 4]
    out, s0, s1 = [], w / 2 + 1.2, L - w / 2 - 1.2
    spec = {"doors": (5.0, 0.35, 0.06, (1.5, 1.68), "#334155"),     # pitch, length, depth, z, colour
            "racks": (3.0, 2.4, 0.6, (0.0, 2.4), "#475569"),
            "carts": (7.0, 0.9, 0.5, (0.0, 0.95), "#CBD5E1")}[kind]
    pitch, ln, dp, z, col = spec
    s = s0 + float(rng.uniform(0, pitch / 2))
    k = 0
    while s + ln <= s1:
        for side in (1, -1):
            if kind == "carts" and rng.random() < 0.6:
                continue
            a = p0 + s * u + side * (w / 2) * n
            b = p0 + (s + ln) * u + side * (w / 2 - dp) * n
            o = {"name": f"{kind}_{tag}_{k}_{'l' if side > 0 else 'r'}",
                 "rect": r2([min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]),
                 "z": list(z), "color": col}
            if kind == "doors":
                num = int(rng.integers(101, 420))
                while str(num) in avoid:
                    num = int(rng.integers(101, 420))
                o["text"] = str(num)
            out.append(o)
        s += pitch
        k += 1
    return out


def generate(seed, P, w=2.0, n_dec=None, stub=5.0, margin=1.5, tries=60, fov_deg=90.0):
    """One route of profile P (load_profile) from `seed`; n_dec overrides P.events."""
    rng = np.random.default_rng(seed)
    w = float(P.get("corridor_width") or w)
    target, classes = P["target"], P["classes"]
    n_dec = tuple(n_dec or P["events"])
    dsafe_min, dsafe_max = float(P["dsafe_min"]), float(P["dsafe_max"])
    p_slow, v_slow, v_cap = float(P["p_slow"]), P["v_slow"], P.get("v_cap")
    legs, corner_leg = P["legs"], P["corner_leg"]
    p_corner, p_cross = float(P["p_corner"]), float(P["p_cross"])
    label_fn = LABELS[P["labels"]["style"]]
    sign_z = tuple(float(z) for z in P.get("sign_z", SIGN_Z))
    avoid = set(re.findall(r"\d+", str(target)))           # door plates never show the target's number
    b = w / 2 + 0.5                                          # decision boundary before the junction centre
    p, d = np.zeros(2), 1                                     # position, heading index
    free, objects, occupied = [], [], []                      # occupied: rects already used (for self-avoidance)
    keep = []                                                 # rects of the current junction (may touch next leg)
    root, cur, n_target = None, None, int(rng.integers(n_dec[0], n_dec[1] + 1))
    pending_path, pending_vmax, k_dec, k_name = [], None, 0, 0
    earlier = []                                              # sign texts passed so far (prompt memory)

    def free_of(r, skip):
        return all(not overlap(r, o, margin) for i, o in enumerate(occupied) if i not in skip)

    while k_dec < n_target:
        placed = False
        for _ in range(tries):
            corner = k_dec > 0 and rng.random() < p_corner
            if corner:
                L = float(rng.uniform(*corner_leg))
            else:
                lo, hi, _ = legs[int(rng.choice(len(legs), p=[x[2] for x in legs]))]
                L = float(rng.uniform(lo, hi))
            L = round(L, 1)
            q = p + L * DIRS[d]
            p_leg0 = p.copy()
            leg_r = rect(p, q, w)
            chk = rect_fwd(p, q, w)                          # without the start square
            if not free_of(chk, keep):
                continue
            if corner:
                nd = (d + int(rng.choice([1, -1]))) % 4
                nxt = q + 6 * DIRS[nd]
                if not free_of(rect_fwd(q, nxt, w), keep + [len(occupied)]) or overlap(rect_fwd(q, nxt, w), chk):
                    continue
                occupied.append(leg_r)
                free.append(leg_r)
                objects += _decor(P.get("decor"), p_leg0, q, d, w, rng, f"c{len(occupied):02d}", avoid)
                keep = [len(occupied) - 1]
                pending_path.append(r2(q))
                if pending_vmax is None and rng.random() < p_slow:
                    pending_vmax = v_slow
                p, d = q, nd
                placed = True
                break
            # decision junction
            opts = (["LEFT", "RIGHT", "STRAIGHT"] if rng.random() < p_cross else
                    [["LEFT", "RIGHT"], ["LEFT", "STRAIGHT"], ["RIGHT", "STRAIGHT"]][int(rng.integers(3))])
            good = str(rng.choice(opts))
            stubs, ok = {}, True
            for o in opts:
                od = (d + TURN[o]) % 4
                e = q + (stub if o != good else 6.0) * DIRS[od]   # correct branch: room for the next leg
                r = rect_fwd(q, e, w)
                if (not free_of(r, keep) or overlap(r, chk)
                        or any(overlap(r, s[1]) for s in stubs.values())):
                    ok = False
                    break
                stubs[o] = (od, r, q + stub * DIRS[od])
            if not ok:
                continue
            placed = True
            break
        if not placed:
            break
        if corner:
            continue

        # ---- decision node -------------------------------------------------------------------------
        occupied.append(leg_r)
        free.append(leg_r)
        keep_new = [len(occupied) - 1]
        for o, (od, r, e) in stubs.items():
            if o != good:
                rr = rect(q, e, w)
                occupied.append(rr)
                free.append(rr)
                keep_new.append(len(occupied) - 1)
        keep = keep_new
        names = list(classes)
        cname = str(rng.choice(names, p=[classes[c]["p"] for c in names]))
        cls = classes[cname]
        approach = L - b
        D_safe = round(float(np.clip(approach - 0.5, dsafe_min, dsafe_max)), 2)
        labels = label_fn(rng, opts, good, P["labels"], target)
        text = "\n".join(ARROW[o].format(labels[o]) for o in ("LEFT", "STRAIGHT", "RIGHT") if o in opts)
        hint = _prompt(rng, P, cls, P["instruction"], earlier)
        n_perp = DIRS[(d + 1) % 4]
        c = q + (w / 2 - 0.15) * DIRS[d]                       # over the far side of the junction
        half = 0.48 * w
        res = int(cls["res"])
        if P.get("legibility_px"):                           # trigger no farther than the sign is readable
            h_txt = text_height(text, 2 * half, sign_z[1] - sign_z[0])
            v_seg = min(float(v_cap or 3.0), 3.0)            # speed limit not drawn yet: the site limit
            back = (int(cls["n_img"]) - 1) * v_seg / 10.0 + (b + w / 2 - 0.15)   # oldest frame -> sign

            def d_read(r):
                return r / 2 / np.tan(np.radians(fov_deg) / 2) * h_txt / float(P["legibility_px"]) - back
            if P.get("res_auto"):                            # smallest measured resolution that reads it
                res = next((r for r in RES_MEASURED if r >= res and d_read(r) >= D_safe),
                           max(res, RES_MEASURED[-1]))
            D_safe = round(float(np.clip(min(D_safe, d_read(res)), dsafe_min, dsafe_max)), 2)
        a0, a1 = c - half * n_perp - 0.04 * DIRS[d], c + half * n_perp + 0.04 * DIRS[d]
        objects.append({"name": f"sign_{k_dec:02d}", "rect": r2([min(a0[0], a1[0]), min(a0[1], a1[1]),
                                                                 max(a0[0], a1[0]), max(a0[1], a1[1])]),
                        "z": list(sign_z), "color": P["sign_color"], "text": text})
        objects += _decor(P.get("decor"), p_leg0, q, d, w, rng, f"d{k_dec:02d}", avoid)
        if cls.get("clutter"):                               # clutter: boxes in the junction corners
            for sgn in (1, -1):
                bc = q - (w / 2 + 0.6) * DIRS[d] + sgn * (w / 2 - 0.3) * n_perp
                objects.append({"name": f"box_{k_dec:02d}_{'l' if sgn > 0 else 'r'}",
                                "rect": r2([bc[0] - 0.22, bc[1] - 0.22, bc[0] + 0.22, bc[1] + 0.22]),
                                "z": [0.0, float(rng.uniform(0.6, 1.3))], "color": "#B45309"})
        node = {"path": pending_path + [r2(q)], "boundary": round(b, 3), "hint": hint, "D_safe": D_safe,
                "workload": {"res": res, "n_img": int(cls["n_img"]), "n_txt": int(cls["n_txt"])},
                "difficulty": cname, "actions": {}}
        vm = v_slow if (pending_vmax is not None or rng.random() < p_slow) else v_cap
        if vm is not None:
            node["v_max"] = vm
        for o, (od, r, e) in stubs.items():
            if o != good:
                k_name += 1
                node["actions"][o] = {"path": [r2(e)], "goal": f"{labels[o]}#{k_name}"}
                if v_cap is not None:
                    node["actions"][o]["v_max"] = v_cap
        if root is None:
            root = node
        else:
            cur["actions"][cur_good] = node
        cur, cur_good = node, good
        earlier.append(" / ".join(text.split("\n")))
        pending_path, pending_vmax = [], None
        p, d = q, stubs[good][0]
        k_dec += 1

    # ---- final leg to the target room ---------------------------------------------------------------
    for L in (8.0, 6.0, 4.0, 2.5):
        q = p + L * DIRS[d]
        if free_of(rect_fwd(p, q + 2.0 * DIRS[d], w + 2.0), keep):
            break
    fr = rect(p, q, w)
    free.append(fr)
    room = rect(q, q + 2.0 * DIRS[d], w + 2.0)
    free.append(room)
    cur["actions"][cur_good] = {"path": pending_path + [r2(q + 1.0 * DIRS[d])], "goal": target}
    if v_cap is not None:
        cur["actions"][cur_good]["v_max"] = v_cap
    return {
        "name": f"{P['title']} {seed:03d}", "order": 100, "usd": "",
        "description": f"generated {P['_name']} route: {k_dec} decisions, corridor width {w} m",
        "instruction": P["instruction"], "wall_h": float(P.get("wall_h", 2.8)), "target": target,
        "generator": {"profile": P["_name"], "sub_seed": int(seed), "corridor_width": w, "decisions": k_dec,
                      "v_cap": v_cap},
        "free": [r2(r) for r in free], "objects": objects, "start": [0.0, 0.0], "route": root,
    }


def _bucket_prompts(c, cfg):
    """Set each decision's n_txt to the measured prompt length closest to its actual question."""
    from env_hil.scenario import Scenario

    scn = Scenario(c, None, w=c["generator"]["corridor_width"], D=cfg["D_safe"], global_cfg=cfg)
    raw = {n.id: n for n in scn.decision_nodes()}

    def walk(node, nid):
        if "actions" not in node:
            return
        tok = len(scn.question(raw[nid])) / 4
        node["workload"]["n_txt"] = _n_txt_bucket(tok)
        node["prompt_tokens_est"] = int(round(tok))
        for a, sub in node["actions"].items():
            walk(sub, f"{nid}/{a}")
    walk(c["route"], "root")


def make_route(profile, s, cfg, n_dec=None, max_tries=200):
    """Route number s of a profile (deterministic in (profile, s)): draws sub-seeds s*1000+k until the walk
    reaches the event count and the route passes env_hil.validate (geometry, sign visibility, prompt)."""
    from env_hil.scenario import Scenario
    from env_hil.validate import check

    P = load_profile(profile) if isinstance(profile, str) else profile
    n_dec = tuple(n_dec or P["events"])
    rejected = []
    for k in range(max_tries):
        c = generate(s * 1000 + k, P, w=float(cfg["corridor_width"]), n_dec=n_dec, fov_deg=float(cfg["camera"]["fov_deg"]))
        if c["generator"]["decisions"] < n_dec[0]:
            rejected.append("short")
            continue
        _bucket_prompts(c, cfg)
        scn = Scenario(c, None, w=c["generator"]["corridor_width"], D=cfg["D_safe"], global_cfg=cfg)
        err, warn, _ = check(scn, cfg, events=n_dec, legibility_px=P.get("legibility_px"), strict_prompt=True)
        if err:
            rejected.append(err[0].split(":")[0])
            continue
        break
    else:
        raise SystemExit(f"{P['_name']} route {s}: no valid route in {max_tries} sub-seeds ({rejected[-5:]})")
    stem = P.get("stem", P["_name"])
    c["name"], c["order"] = f"{P['title']} {s:03d}", 100 + s
    c["usd"] = f"scenes/routes/{stem}_{s:03d}.usda"
    c["generator"].update(seed=int(s), rejected=len(rejected), events=list(n_dec), warnings=len(warn),
                          profile_file=Path(P["_file"]).name,
                          profile_cfg={k: v for k, v in P.items() if not k.startswith("_")})
    return c


def target_nodes(c):
    """Decision nodes of the target route of a route dict, in order."""
    nodes, n = [], c["route"]
    while "actions" in n:
        nodes.append(n)
        n = next((s for s in n["actions"].values() if "actions" in s or s.get("goal") == c["target"]), None)
        if n is None:
            break
    return nodes


def summary(c):
    nodes = target_nodes(c)
    pts = [np.array(c["start"])]
    m = c["route"]
    while True:
        pts += [np.array(x) for x in m["path"]]
        if "actions" not in m:
            break
        m = next(s for s in m["actions"].values() if "actions" in s or s.get("goal") == c["target"])
    length = float(sum(np.hypot(*(b - a)) for a, b in zip(pts, pts[1:])))
    ds = [x["D_safe"] for x in nodes]
    cls = [x["difficulty"] for x in nodes]
    g = c.get("generator", {})
    cap = g.get("v_cap")
    slow = sum(x.get("v_max", np.inf) < (cap if cap is not None else np.inf) for x in nodes)
    mix = "/".join(f"{k} {cls.count(k)}" for k in dict.fromkeys(cls))
    wl = sorted({f"{x['workload']['res']}x{x['workload']['n_img']}t{x['workload']['n_txt']}" for x in nodes})
    return (f"{c['name']}: {len(nodes)} decisions, {length:.0f} m, D_safe {min(ds):.1f}-{max(ds):.1f} m "
            f"(mean {np.mean(ds):.1f}), {mix}, inputs {len(wl)}, slow zones {slow}"
            + (f", site limit {cap} m/s" if cap is not None else "") + f", {len(c['objects'])} objects"
            + (f" [{g['rejected']} sub-seeds rejected]" if g.get("rejected") else ""))


def route_row(c, f):
    """Manifest line of a route: what defines the task, so every policy is run on the same file."""
    import hashlib

    nodes = target_nodes(c)
    g = c["generator"]
    return dict(file=Path(f).name, profile=g["profile"], seed=g["seed"], sub_seed=g["sub_seed"],
                decisions=len(nodes), corridor_width=g["corridor_width"],
                D_safe_min=min(x["D_safe"] for x in nodes), D_safe_max=max(x["D_safe"] for x in nodes),
                sha256=hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16])


def write_route(c, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        yaml.safe_dump(c, fh, sort_keys=False, allow_unicode=True, width=140)
    return out


def update_manifest(rows, path):
    """routes manifest (CSV, one line per route file); lines of regenerated files are replaced."""
    import pandas as pd

    path = Path(path)
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old.file.isin(new.file)], new]).sort_values("file")
    new.to_csv(path, index=False)
    return path


def ensure_routes(profile, seeds, cfg, out=ROUTES, regenerate=False):
    """Route files of a profile for the given seeds (generated once, then reused): [paths]."""
    P = load_profile(profile)
    stem = P.get("stem", P["_name"])
    paths, rows = [], []
    for s in seeds:
        f = Path(out) / f"{stem}_{s:03d}.yaml"
        if regenerate or not f.exists():
            write_route(make_route(P, s, cfg), f)
            with open(f) as fh:
                rows.append(route_row(yaml.safe_load(fh), f))
        paths.append(f)
    if rows:
        update_manifest(rows, Path(out) / "manifest.csv")
    return paths


MODES = {"random": ["random"], "custom": ["office", "warehouse", "hospital"], "minimal": ["minimal"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=list(MODES), default="random",
                   help="random: generic routes; custom: office + warehouse + hospital; minimal: the 10-event "
                        "scenario env_hil/scenarios/minimal_10.yaml")
    p.add_argument("--profile", nargs="*", default=None,
                   help="profile names in env_hil/profiles/ or YAML paths (instead of --mode)")
    p.add_argument("--n", type=int, default=20, help="routes per profile")
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--events", default=None, help="min:max decision events (default: the profile's)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides (corridor_width, D_safe)")
    p.add_argument("--out", default=str(ROUTES))
    p.add_argument("--usd", action="store_true", help="also export the USD scenes (needs pxr: env_isaacsim python)")
    a = p.parse_args()
    cfg = C.load(overrides=a.set)
    n_dec = tuple(int(x) for x in a.events.split(":")) if a.events else None
    out = Path(a.out)
    rows, files = [], []
    if a.mode == "minimal" and not a.profile:
        c = make_route("minimal", a.seed0, cfg, n_dec)
        c.update(name="Minimal 10", order=10, usd="scenes/minimal_10.usda",
                 description="minimal 10-event route for the first Isaac Sim <-> Jetson real-time loop")
        f = write_route(c, SCENARIOS / "minimal_10.yaml")
        print(summary(c), "->", f)
        files.append(f)
    else:
        for prof in (a.profile or MODES[a.mode]):
            P = load_profile(prof)
            stem = P.get("stem", P["_name"])
            for s in range(a.seed0, a.seed0 + a.n):
                c = make_route(P, s, cfg, n_dec)
                f = write_route(c, out / f"{stem}_{s:03d}.yaml")
                rows.append(route_row(c, f))
                files.append(f)
                print(summary(c), "->", f)
        print("manifest:", update_manifest(rows, out / "manifest.csv"))
    if a.usd:
        from env_hil.build_usd import build
        from env_hil.scenario import Scenario
        for f in files:
            scn = Scenario.load(f, cfg)
            print("USD:", build(scn))


if __name__ == "__main__":
    main()

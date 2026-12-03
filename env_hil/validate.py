"""Geometric and task checks of a scenario (generated routes and hand-written YAMLs alike).

Errors (the generator rejects the route and draws the next sub-seed):
    path        every route (target and dead ends) keeps the robot footprint (config robot.radius) clear of
                walls and floor objects, sampled every 5 cm
    order       along the target route: start <= trigger_i < boundary_i, boundary_i < trigger_{i+1}
                (a decision is never queried before the previous one is decided), D_i > 0
    approach    trigger -> boundary is one straight piece (the camera looks down the corridor at the junction)
    boundary    the decision boundary lies before the junction square (centre - w/2) and spans the corridor
                wall to wall (cross segment of length ~w)
    sign        (generated routes: sign_<k> per decision) in the camera's horizontal / vertical field of view
                from the trigger point and in line of sight (walls, racks, boxes block; 3-D ray at camera
                height -> sign centre)
    prompt      the VLM question names the task, the situation and the allowed actions, and nothing of the
                answer: no action word (LEFT / RIGHT / STRAIGHT) in the situation hint (generated routes; a
                hand-written hint that explains the actions only gets a warning)
    events      number of decisions within the profile's range (if given)
    semantic    (generated routes) the sign is solvable from the task: the row of the correct branch leads to the
                target (its name, or a room / rack range holding the target number, same aisle letter; rows marked
                CLOSED / STAFF ONLY never do) and no other row does; an error with strict_prompt, else a warning
    legibility  error below legibility_px (profile key / --legibility): cap height of the sign text in pixels of
                that event's image, at the distance of the OLDEST frame of the query (n_img - 1 camera periods
                before the trigger at the segment's speed limit)
Warnings (reported, not rejected):
    legibility  text below config validate.legibility_px (default 10 px) when no error threshold is set
    occlusion   one end of the sign is not in line of sight from the trigger (clutter, racks)
    prompt_len  estimated prompt tokens (chars / 4) far from the event's measured n_txt

  python env_hil/validate.py env_hil/scenarios/routes/office_000.yaml    # or --routes 'office_*', --all
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env_hil import config as C  # noqa: E402
from env_hil.camera import text_height  # noqa: E402
from env_hil.lidar import Footprint  # noqa: E402
from env_hil.scenario import CELL, Polyline, Scenario  # noqa: E402

ACTION_WORDS = re.compile(r"\b(LEFT|RIGHT|STRAIGHT)\b", re.I)


def _turn_free(route, s0, s1, tol=1e-3):
    """No vertex with a heading change strictly between s0 and s1."""
    for sc, _ in route.corners(min_deg=1):
        if s0 + tol < sc < s1 - tol:
            return False
    return True


def _los(scn, p0, z0, p1, z1, stop=0.15):
    """3-D line of sight p0 (height z0) -> p1 (height z1), ending `stop` m before p1."""
    d = np.hypot(*(p1 - p0))
    n = max(2, int((d - stop) / (CELL / 2)))
    ny, nx = scn.grid.shape
    for t in np.linspace(0, (d - stop) / d, n):
        q, z = p0 + t * (p1 - p0), z0 + t * (z1 - z0)
        i, j = int((q[0] - scn.x0) / CELL), int((q[1] - scn.y0) / CELL)
        if not (0 <= i < nx and 0 <= j < ny):
            return False
        c = scn.grid[j, i]
        if c == 0:
            return False
        if c > 0:
            o = scn.objects[c - 1]
            if o.z[0] <= z <= o.z[1] and not o.name.startswith("sign_"):
                return False
    return True


_RANGE = re.compile(r"\b([A-Z]?)(\d+)\s*-\s*([A-Z]?)(\d+)\b")
_ROW_ACTION = (("←", "LEFT"), ("↑", "STRAIGHT"), ("→", "RIGHT"))


def leads_to(label, target):
    """True if a sign row's destination label leads to the target (name, or a range holding its number)."""
    lab, tgt = label.upper(), str(target).upper()
    if "CLOSED" in lab or "STAFF ONLY" in lab:
        return False
    m = re.fullmatch(r"([A-Z]*)\s*(\d+)", tgt)
    ranges = _RANGE.findall(lab)
    if m and ranges:
        pfx, num = m.group(1), int(m.group(2))
        return any(int(lo) <= num <= int(hi) and (not a or a == pfx[-1:]) for a, lo, _, hi in ranges)
    return re.search(rf"\b{re.escape(tgt)}\b", lab) is not None


def sign_rows(text):
    """{action: label} of a direction sign's rows (env_hil.gen_routes.ARROW)."""
    out = {}
    for line in text.split("\n"):
        for ch, act in _ROW_ACTION:
            if ch in line:
                out[act] = line.replace(ch, "").strip()
    return out


def check(scn, cfg, events=None, legibility_px=None, strict_prompt=False):
    """(errors, warnings, info) lists of strings / dict of per-decision numbers."""
    err, warn, info = [], [], []
    warn_px = float(cfg.get("validate", {}).get("legibility_px", 10))
    w = float(scn.cfg.get("generator", {}).get("corridor_width", scn.env["w"]))
    D = float(cfg["D_safe"])
    cam = cfg["camera"]
    fov = np.radians(cam["fov_deg"])
    foot = Footprint(scn, float(cfg["robot"]["radius"]))

    for g in scn.goals():                                       # footprint along every route
        r = scn.route_to(g)
        for s in np.arange(0.0, r.length, 0.05):
            x, y = r.pos(s)[0]
            if foot.collides(x, y):
                err.append(f"path: route to {g} hits a wall / object at s={s:.2f} m ({x:.2f}, {y:.2f})")
                break

    route = scn.route_to()
    b = scn.boundaries(D)
    if events is not None and not events[0] <= len(b) <= events[1]:
        err.append(f"events: {len(b)} decisions, profile wants {events[0]}-{events[1]}")
    segs = scn.segments(D)
    signs = {o.name: o for o in scn.objects if o.name.startswith("sign_")}
    s_prev_b, s_end = 0.0, route.length
    for k, (n, sb, st) in enumerate(b):
        tag = f"decision {k} ({n.id})"
        s_junction = sb + n.boundary
        if st < 0:
            err.append(f"order: {tag} trigger before the start (s={st:.2f})")
        if k and st <= s_prev_b:
            err.append(f"order: {tag} trigger {st:.2f} m not after the previous boundary {s_prev_b:.2f} m")
        if segs[n.id] <= 0:
            err.append(f"order: {tag} segment length {segs[n.id]:.2f} m")
        if not _turn_free(route, max(st, 0), s_junction):
            err.append(f"approach: {tag} has a corner between trigger and junction")
        if n.boundary < w / 2 - 1e-6:
            err.append(f"boundary: {tag} boundary {n.boundary:.2f} m inside the junction square (w/2={w / 2:.2f})")
        a0, a1 = scn.cross_segment(route.pos(sb)[0], route.heading(sb))
        span = float(np.hypot(*(a1 - a0)))
        if abs(span - w) > 0.25:
            err.append(f"boundary: {tag} spans {span:.2f} m, corridor is {w:.2f} m (not a clean corridor cut)")
        # prompt: task + situation + actions, nothing of the answer
        if ACTION_WORDS.search(n.hint or ""):           # may only explain the actions; check it gives no answer
            (err if strict_prompt else warn).append(f"prompt: {tag} hint names an action: {n.hint!r}")
        # the answer format belongs to the protocol (vlm.protocol), not to the situation text
        if re.search(r"(?i)answer with|one word|nothing else|reply (only|exactly)", n.hint or ""):
            (err if strict_prompt else warn).append(f"prompt: {tag} hint fixes the answer format: {n.hint[:60]!r}...")
        q = scn.question(n)
        res, n_img, n_txt = scn.workload_of(n, cfg)
        tok = len(q) / 4
        if n_txt >= 128 and not 0.4 * n_txt <= tok <= 2.0 * n_txt:
            warn.append(f"prompt_len: {tag} ~{tok:.0f} tokens for n_txt={n_txt}")
        rec = dict(node=n.id, D_safe=scn.D_of(n, D), D_i=segs[n.id], res=res, n_img=n_img, n_txt=n_txt,
                   tok=round(tok), v_max=float(n.v_max))
        # sign of this decision (generated routes)
        sg = signs.get(f"sign_{k:02d}")
        if sg is not None:
            p_cam, th = route.pos(max(st, 0))[0], route.heading(max(st, 0))
            x0, y0, x1, y1 = sg.rect
            c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            zc = (sg.z[0] + sg.z[1]) / 2
            dv = c - p_cam
            dist = float(np.hypot(*dv))
            ang = (np.arctan2(dv[1], dv[0]) - th + np.pi) % (2 * np.pi) - np.pi
            W = res
            H = res * 3 // 4
            f = W / 2 / np.tan(fov / 2)
            vfov = 2 * np.arctan(H / 2 / f)
            elev = np.arctan2(sg.z[1] - cam["height"], dist)
            if abs(ang) > fov / 2:
                err.append(f"sign: {tag} sign {np.degrees(ang):.0f} deg off the camera axis (fov {cam['fov_deg']})")
            if elev > vfov / 2:
                err.append(f"sign: {tag} sign top above the image ({np.degrees(elev):.0f} deg)")
            if not _los(scn, p_cam, cam["height"], c, zc):
                err.append(f"sign: {tag} sign not in line of sight from the trigger point")
            else:
                ends = [np.array([x0, y0]), np.array([x1, y1])]
                if not all(_los(scn, p_cam, cam["height"], e_ + 0.1 * (c - e_), zc) for e_ in ends):
                    warn.append(f"occlusion: {tag} part of the sign hidden from the trigger point")
            # oldest frame of the query: n_img - 1 camera periods before the trigger at the speed limit
            v_seg = min(float(n.v_max), float(cfg.get("policy", {}).get("v_max", 3.0)))
            dist_old = dist + (n_img - 1) * v_seg / float(cam["hz"])
            px = f * text_height(sg.text, max(x1 - x0, y1 - y0), sg.z[1] - sg.z[0]) / max(dist_old, 1e-3)
            rec.update(sign_dist=round(dist, 2), text_px=round(px, 1))
            if legibility_px and px < legibility_px - 0.05:
                err.append(f"legibility: {tag} sign text {px:.1f} px < {legibility_px} px in the oldest frame "
                           f"({dist_old:.1f} m, {W} px)")
            elif px < warn_px - 0.05:
                warn.append(f"legibility: {tag} sign text ~{px:.1f} px high in the oldest frame ({dist_old:.1f} m, "
                            f"{W} px)")
            # semantic: the correct row leads to the target, no other row does
            rows, truth = sign_rows(sg.text), scn.truth(n)
            good = [a_ for a_, lab in rows.items() if leads_to(lab, scn.target)]
            if truth is not None and good != [truth]:
                (err if strict_prompt else warn).append(
                    f"semantic: {tag} rows leading to {scn.target}: {good or 'none'}, correct branch {truth} "
                    f"({sg.text!r})")
        info.append(rec)
        s_prev_b = sb
    if b and b[-1][1] >= s_end:
        err.append("order: last boundary past the route end")
    return err, warn, info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="*", help="scenario YAMLs")
    p.add_argument("--routes", default=None, metavar="GLOB", help="generated routes (env_hil/scenarios/routes)")
    p.add_argument("--all", action="store_true", help="every scenario in env_hil/scenarios/")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("-v", action="store_true", help="per-decision table")
    p.add_argument("--legibility", type=float, default=None, metavar="PX",
                   help="error below this sign text height [px] in the oldest frame (default: warnings only)")
    p.add_argument("--strict", action="store_true", help="semantic / prompt findings are errors")
    a = p.parse_args()
    cfg = C.load(overrides=a.set)
    files = list(a.files)
    if a.routes:
        from env_hil.gen_routes import ROUTES
        files += [str(f) for f in sorted(ROUTES.glob(a.routes + ("" if a.routes.endswith(".yaml") else ".yaml")))]
    if a.all:
        files += Scenario.available()
    bad = 0
    for f in files:
        scn = Scenario.load(f, cfg)
        err, warn, info = check(scn, cfg, legibility_px=a.legibility, strict_prompt=a.strict)
        bad += bool(err)
        print(f"{scn.name}: {'OK' if not err else f'{len(err)} errors'}, {len(warn)} warnings, {len(info)} decisions")
        for e in err:
            print("  ERROR", e)
        legible = [w_ for w_ in warn if w_.startswith("legibility")]
        for w_ in warn:
            if not w_.startswith("legibility") or a.v:
                print("  warn ", w_)
        if legible and not a.v:
            print(f"  warn  legibility: {len(legible)} decisions with sign text < "
                  f"{cfg.get('validate', {}).get('legibility_px', 10)} px in the oldest frame (-v lists them)")
        if a.v:
            import pandas as pd
            print(pd.DataFrame(info).to_string(index=False))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

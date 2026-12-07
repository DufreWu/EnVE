r"""Obs. 1.3-S renderer (Isaac Sim 6, headless): continuous RGB sequences along straight trajectories with per-frame,
per-object ground truth.  Design from exps/obs13_seq.py; free-floor map from exps/obs13_scene_probe.py.

    OMNI_KIT_ACCEPT_EULA=YES ~/miniconda3/envs/env_isaacsim/bin/python exps/obs13_seq_render.py --phase seqpilot \
        [--traj seq0_sat_d0_c0 ...] [--frames N] [--out DIR]

Camera = the Obs. 1.3 nominal ZED Mini model (exps/obs13_render.py): 1280 x 720, fx = fy = 640, height 1.0 m, pitch
-10 deg, heading = trajectory direction; VLM input = crop x 160..1119 -> PIL BILINEAR 448 x 336.
Per trajectory: a straight corridor of free floor is chosen in the scene (all cells of a layout get the same corridor:
seeded by the layout id), scene props of the target / confounding classes are deactivated in every cell (HIDE +
CONFOUND), other small props (pallets, piles, carts, papers ...) only in clutter = 0 cells (CLEAN).
Pass 1 renders every frame (RGB + instance segmentation); pass 2 re-renders the segmentation with the environment,
walls and clutter hidden -> unoccluded pixels of every target / distractor -> visible fraction.
Outputs (data/obs13seq/<traj>/): img/f0000.png ..., frames.csv (pose, travel distance), objects_gt.csv (per frame and
object: in_fov, proj_p, vis_px, p, bbox, truncated, unocc_px, unocc_p, vis_frac), meta.json (corridor, world poses,
dims, camera, hidden prims).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from obs13_render import CAM_H, CAM_PITCH, CROP, CX, CY, FX, FY, H, IH, IW, SC, SCENES, W, cam_axes, project  # noqa

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "obs13seq"
HIDE = re.compile(r"chair|box|tool|kit|crate|carton|case|stool|bench|seat|sofa|couch|armchair", re.I)
CONFOUND = re.compile(r"barel|barrel|bucket|cone|extinguisher|forklift|sign|bottle|fusebox|emergency", re.I)
CLEAN = re.compile(r"palette|pallet|pile|cart|paper|note|decal|trash", re.I)


def corridor(fm, need, seed, yaws=(0, 90, 180, 270)):
    """Choose a start point / heading such that every sample of the layout rectangle (s0..s1, l0..l1, path coords)
    lies on a free floor cell. Among feasible candidates prefer the longest free sight line beyond s1."""
    import numpy as np
    x, y, free = fm["x"], fm["y"], fm["free"]
    st = x[1] - x[0]
    s0, s1, l0, l1 = need
    ss, ll = np.arange(s0, s1 + 1e-6, st), np.arange(l0, l1 + 1e-6, st)
    S, Lg = np.meshgrid(ss, ll, indexing="ij")
    rng = np.random.default_rng(seed)
    cand = np.argwhere(free)
    rng.shuffle(cand)
    best = None

    def ok(px, py, yaw, S, Lg):
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        X = px + S * c + Lg * s
        Y = py + S * s - Lg * c
        i = np.floor((X - x[0] + st / 2) / st).astype(int)
        j = np.floor((Y - y[0] + st / 2) / st).astype(int)
        if i.min() < 0 or j.min() < 0 or i.max() >= len(x) or j.max() >= len(y):
            return False
        return bool(free[i, j].all())

    for (i, j) in cand[:20000]:
        for yaw in yaws:
            if ok(x[i], y[j], yaw, S, Lg):
                ext = 0.0
                for e in np.arange(0.5, 20.01, 0.5):     # free sight line beyond the layout (centre +-0.5 m)
                    if not ok(x[i], y[j], yaw, np.full((1, 3), s1 + e), np.array([[-0.5, 0, 0.5]])):
                        break
                    ext = e
                if best is None or ext > best[3]:
                    best = (float(x[i]), float(y[j]), float(yaw), ext)
                if best[3] >= 20:
                    return best
    return best


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--traj", nargs="*", default=None)
    ap.add_argument("--frames", type=int, default=0, help="limit frames per trajectory (test)")
    ap.add_argument("--subframes", type=int, default=12)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seg-frames", default="", help="CSV (traj, frame): render only these frames and save per-object "
                    "visible / unoccluded instance masks + unrounded pixel counts (review diagnostics; use with --out)")
    a = ap.parse_args()
    OUT = Path(a.out)

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})
    import numpy as np
    import omni.kit.commands
    import omni.replicator.core as rep
    import omni.usd
    from isaacsim.core.utils.semantics import add_labels
    from isaacsim.core.utils.stage import add_reference_to_stage, open_stage
    from isaacsim.storage.native import get_assets_root_path
    from PIL import Image
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    root = get_assets_root_path()
    D = ROOT / "data" / "obs13seq"
    T = list(csv.DictReader(open(D / f"trajectories_{a.phase}.csv")))
    Ob = list(csv.DictReader(open(D / f"objects_{a.phase}.csv")))
    segsel = {}
    if a.seg_frames:
        for r in csv.DictReader(open(a.seg_frames)):
            segsel.setdefault(r["traj"], set()).add(int(r["frame"]))
        T = [t for t in T if t["traj"] in segsel]
    if a.traj:
        T = [t for t in T if t["traj"] in a.traj]
    cfgp = D / f"phase_cfg_{a.phase}.json"            # held-out scenes: corridor margins + extra props to deactivate
    rcfg = dict(margin_s=1.0, margin_l=0.8, hide_extra="")
    if cfgp.exists():
        rcfg.update(json.load(open(cfgp)).get("render", {}))
    HIDE_X = re.compile(rcfg["hide_extra"]) if rcfg["hide_extra"] else None
    log = open(OUT / "render_log.txt", "a")

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        log.write(time.strftime("%H:%M:%S ") + s + "\n")
        log.flush()

    def settle(n=10):
        for _ in range(n):
            app.update()

    asset_info = {}
    for scene in dict.fromkeys(t["scene"] for t in T):
        todo = [t for t in T if t["scene"] == scene and not (OUT / t["traj"] / "done").exists()]
        if not todo:
            continue
        fm = dict(np.load(D / "floormap" / f"floormap_{scene}.npz"))
        fz = float(fm["floor_z"])
        say("scene", scene, "trajectories", len(todo), "floor_z", fz)
        t0 = time.time()
        open_stage(root + SCENES[scene])
        settle(80)
        say("loaded in", round(time.time() - t0), "s")
        stage = omni.usd.get_context().get_stage()
        mpu = UsdGeom.GetStageMetersPerUnit(stage)
        groups = {"hide": [], "clean": []}
        for p in stage.Traverse():
            ps = p.GetPath().pathString
            if not p.IsActive() or ps.count("/") < 2 or ps.startswith("/Render") or ps.startswith("/World/seq") \
                    or not p.IsA(UsdGeom.Imageable) or "floor" in ps.lower() or "wall" in p.GetName().lower():
                continue
            n = p.GetName()
            if HIDE.search(n) or CONFOUND.search(n) or (HIDE_X is not None and HIDE_X.search(n)):
                groups["hide"].append(p.GetPath())
            elif CLEAN.search(n):
                groups["clean"].append(p.GetPath())
        for k in groups:
            groups[k] = [h for h in groups[k] if not any(h != o and h.HasPrefix(o) for o in groups[k])]
        for path in groups["hide"]:
            pr = stage.GetPrimAtPath(path)
            if pr and pr.IsValid():
                pr.SetActive(False)
        say("deactivated", len(groups["hide"]), "target/confound props;", len(groups["clean"]), "clutter-type props")
        env_top = [p for p in stage.GetPseudoRoot().GetChildren()
                   if p.GetPath().pathString not in ("/Render", "/World")]
        wp = stage.GetPrimAtPath("/World")
        if wp:
            env_top += [c for c in wp.GetChildren() if not c.GetName().startswith(("seq", "zedcam", "Looks"))]

        cam = UsdGeom.Camera.Define(stage, "/World/zedcam")
        ap_mm = 20.955
        cam.CreateHorizontalApertureAttr(ap_mm)
        cam.CreateVerticalApertureAttr(ap_mm * H / W)
        cam.CreateFocalLengthAttr(FX * ap_mm / W)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05 / mpu, 300.0 / mpu))

        def set_cam(x, y, yaw):
            xf = UsdGeom.Xformable(cam.GetPrim())
            xf.ClearXformOpOrder()
            m = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90) * Gf.Rotation(Gf.Vec3d(0, 0, 1), -90))
            m = m * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 1, 0), -CAM_PITCH)) \
                * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw))
            m.SetTranslateOnly(Gf.Vec3d(x / mpu, y / mpu, (fz + CAM_H) / mpu))
            xf.AddTransformOp().Set(m)

        rp = rep.create.render_product("/World/zedcam", (W, H))
        A = {k: rep.AnnotatorRegistry.get_annotator(k) for k in ("rgb", "instance_id_segmentation")}
        for x in A.values():
            x.attach(rp)
        corr_cache = {}
        for t in todo:
            tid = t["traj"]
            od = OUT / tid
            (od / "img").mkdir(parents=True, exist_ok=True)
            objs = [o for o in Ob if o["traj"] == tid]
            clutter = int(t["clutter"])
            for path in groups["clean"]:
                pr = stage.GetPrimAtPath(path)
                if pr and pr.IsValid():
                    pr.SetActive(bool(clutter))
            settle(5)
            # corridor (same for every cell of a layout): rectangle covering the path and all layout objects
            lay = t["layout"]
            L = float(t["length"])
            if lay not in corr_cache:
                pre = tid.split("_")[0] + "_"             # all cells of this layout (incl. clutter / distractors)
                allo = [o for o in Ob if o["traj"].startswith(pre)]
                ss = [float(o["s"]) + sg * (float(o["size_m"]) / 2 if o["role"] == "wall" else 0.0)
                      for o in allo for sg in (-1, 1)] + [0.0, L]
                ls = [float(o["lat"]) for o in allo] + [0.0]
                need = (min(ss) - rcfg["margin_s"], max(ss) + rcfg["margin_s"], min(ls) - rcfg["margin_l"],
                        max(ls) + rcfg["margin_l"])
                corr_cache[lay] = (corridor(fm, need, zlib.crc32(lay.encode())), need)
            cor, need = corr_cache[lay]
            if cor is None:
                say("NO-CORRIDOR", tid, "need", need)
                continue
            px, py, psi, ext = cor
            fv = np.array([math.cos(math.radians(psi)), math.sin(math.radians(psi))])
            rv = np.array([math.sin(math.radians(psi)), -math.cos(math.radians(psi))])
            say("traj", tid, "corridor start", round(px, 2), round(py, 2), "yaw", psi, "sightline beyond +", ext)
            # ---- objects
            UsdGeom.Xform.Define(stage, "/World/seqobj")
            placed = []
            for o in objs:
                tp = f"/World/seqobj/{o['oid']}"
                outer = UsdGeom.Xform.Define(stage, tp)
                if o["cls"] == "wall":                # exact cuboid (the SM_WallA asset leaves seams between segments)
                    cube = UsdGeom.Cube.Define(stage, tp + "/geom")
                    cube.CreateSizeAttr(1.0 / mpu)
                    placed.append((o, outer, cube.GetPrim()))
                    continue
                url = root + o["asset"]
                inner = add_reference_to_stage(url, tp + "/geom")
                if url not in asset_info:
                    s2 = Usd.Stage.Open(url)
                    asset_info[url] = (UsdGeom.GetStageMetersPerUnit(s2), UsdGeom.GetStageUpAxis(s2))
                amp, up = asset_info[url]
                xi = UsdGeom.XformCommonAPI(inner)
                if up == "Y":
                    xi.SetRotate(Gf.Vec3f(90, 0, 0))
                ku = amp / mpu
                xi.SetScale(Gf.Vec3f(ku, ku, ku))
                placed.append((o, outer, inner))
            settle(30)
            bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
            world = []
            for o, outer, inner in placed:
                b0 = bc.ComputeWorldBound(outer.GetPrim()).ComputeAlignedRange()
                lo0, hi0 = np.array(b0.GetMin()) * mpu, np.array(b0.GetMax()) * mpu
                d0 = hi0 - lo0
                size = float(o["size_m"])
                if o["size_ref"] == "wall":
                    long_x = True                       # unit cube -> (length along the wall, 0.05 m, 2.5 m)
                    k = np.array([size / d0[0], 0.05 / d0[1], 2.5 / d0[2]])
                    yaw = psi + (90.0 if float(o["yaw_rel"]) == 90 else 0.0)
                else:
                    ref = d0[2] if o["size_ref"] == "height" else d0.max()
                    k = np.full(3, size / ref)
                    yaw = psi + 180.0 + float(o["yaw_rel"])
                G = np.array([px, py]) + float(o["s"]) * fv + float(o["lat"]) * rv
                ctr = (lo0 + hi0) / 2
                off = np.array([ctr[0] * k[0], ctr[1] * k[1], lo0[2] * k[2]])
                c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
                off = np.array([c * off[0] - s * off[1], s * off[0] + c * off[1], off[2]])
                xo = UsdGeom.XformCommonAPI(outer)
                xo.SetScale(Gf.Vec3f(*[float(v) for v in k]))
                xo.SetRotate(Gf.Vec3f(0, 0, float(yaw)))
                xo.SetTranslate(Gf.Vec3d(*((np.array([G[0], G[1], fz]) - off) / mpu)))
                mpath = f"/World/Looks/m_{tid}_{o['oid']}"
                omni.kit.commands.execute("CreateMdlMaterialPrim", mtl_url="OmniPBR.mdl", mtl_name="OmniPBR",
                                          mtl_path=mpath)
                sh = UsdShade.Shader(stage.GetPrimAtPath(mpath + "/Shader"))
                sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(
                    Gf.Vec3f(float(o["r"]), float(o["g"]), float(o["b"])))
                sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(o["roughness"]))
                mat = UsdShade.Material(stage.GetPrimAtPath(mpath))
                for p in Usd.PrimRange(outer.GetPrim()):
                    if p.IsA(UsdGeom.Gprim):
                        UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
                add_labels(outer.GetPrim(), labels=[o["role"]], instance_name="class")
                dims = d0 * k
                if o["size_ref"] == "wall" and not long_x:
                    dims = dims[[1, 0, 2]]
                ex, ey = (dims[0] / 2, dims[1] / 2) if o["size_ref"] == "wall" else (dims[0] / 2, dims[1] / 2)
                cz = np.array([[sx * ex, sy * ey, sz * dims[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (0, 1)])
                cy_, sy_ = math.cos(math.radians(yaw if o["size_ref"] != "wall" else psi)), \
                    math.sin(math.radians(yaw if o["size_ref"] != "wall" else psi))
                Rz = np.array([[cy_, -sy_, 0], [sy_, cy_, 0], [0, 0, 1]])
                corners = cz @ Rz.T + np.array([G[0], G[1], fz])
                world.append(dict(oid=o["oid"], role=o["role"], cls=o["cls"], colour=o["colour"], query=o["query"],
                                  size_m=size, x=float(G[0]), y=float(G[1]), yaw=float(yaw % 360),
                                  dims=[round(float(v), 3) for v in dims], corners=corners.round(3).tolist()))
            settle(20)
            n = int(round(L / float(t["step"]))) + 1
            if a.frames:
                n = min(n, a.frames)
            track = [w for w in world if w["role"] in ("A", "B", "dA", "dB")]
            frames, gt = [], {}
            oid_of = {}

            def seg_stats(seg):
                data, info = seg["data"], seg["info"]["idToLabels"]
                res = {}
                for w in track:
                    pre = f"/World/seqobj/{w['oid']}"
                    ids = [int(i) for i, pth in info.items() if str(pth) == pre or str(pth).startswith(pre + "/")]
                    m = np.isin(data[:, CROP[0]:CROP[2]], ids) if ids else None
                    if m is None or not m.any():
                        res[w["oid"]] = (0, None, 0)
                        continue
                    ys, xs = np.where(m)
                    bb = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
                    tr = int(bb[0] == 0 or bb[2] == m.shape[1] or bb[1] == 0 or bb[3] == m.shape[0])
                    res[w["oid"]] = (int(m.sum()), bb, tr)
                return res

            tt = time.time()
            idx = sorted(segsel[tid]) if segsel else list(range(n))
            masks = {}

            def obj_masks(seg):
                data, info = seg["data"], seg["info"]["idToLabels"]
                res = {}
                for w in track:
                    pre = f"/World/seqobj/{w['oid']}"
                    ids = [int(i) for i, pth in info.items() if str(pth) == pre or str(pth).startswith(pre + "/")]
                    res[w["oid"]] = (np.isin(data[:, CROP[0]:CROP[2]], ids) if ids else
                                     np.zeros((H, CROP[2] - CROP[0]), bool), ids)
                return res
            for i in idx:
                s = i * float(t["step"])
                cxy = np.array([px, py]) + s * fv
                set_cam(cxy[0], cxy[1], psi)
                rep.orchestrator.step(rt_subframes=a.subframes)
                rgb = A["rgb"].get_data()[..., :3]
                segd = A["instance_id_segmentation"].get_data()
                st = seg_stats(segd)
                if segsel:
                    masks[i] = {"vis": obj_masks(segd)}
                Image.fromarray(rgb).crop(CROP).resize((IW, IH), Image.BILINEAR).save(od / "img" / f"f{i:04d}.png")
                frames.append(dict(traj=tid, frame=i, s=round(s, 3), cam_x=round(float(cxy[0]), 4),
                                   cam_y=round(float(cxy[1]), 4), cam_z=round(fz + CAM_H, 3), cam_yaw=psi,
                                   cam_pitch=CAM_PITCH, image=f"obs13seq/{tid}/img/f{i:04d}.png"))
                C = np.array([cxy[0], cxy[1], fz + CAM_H])
                for w in track:
                    u, v, z = project(np.array(w["corners"]), C, psi, CAM_PITCH)
                    front = z > 0.05
                    if front.any():
                        u0, u1 = max(u[front].min(), CROP[0]), min(u[front].max(), CROP[2])
                        v0, v1 = max(v[front].min(), 0), min(v[front].max(), H)
                        infov = int(front.all() and u1 > u0 and v1 > v0)
                        pp = math.sqrt(max(u1 - u0, 0) * max(v1 - v0, 0)) * SC if infov else 0.0
                    else:
                        infov, pp = 0, 0.0
                    px_, bb, tr = st[w["oid"]]
                    row = dict(traj=tid, frame=i, s=round(s, 3), oid=w["oid"], role=w["role"], cls=w["cls"],
                               colour=w["colour"], query=w["query"], size_m=w["size_m"],
                               dist=round(float(np.linalg.norm(np.array([w["x"], w["y"]]) - cxy)), 3),
                               in_fov=infov, proj_p=round(pp, 2), vis_px=round(px_ * SC * SC, 2), truncated=tr)
                    if bb is not None:
                        bw, bh = (bb[2] - bb[0]) * SC, (bb[3] - bb[1]) * SC
                        row.update(bbox_x0=round(bb[0] * SC, 2), bbox_y0=round(bb[1] * SC, 2),
                                   bbox_x1=round(bb[2] * SC, 2), bbox_y1=round(bb[3] * SC, 2), p=round(math.sqrt(bw * bh), 3))
                    else:
                        row.update(bbox_x0="", bbox_y0="", bbox_x1="", bbox_y1="", p=0.0)
                    gt[(i, w["oid"])] = row
                if i % 50 == 0:
                    say(tid, "frame", i, "/", n, round(time.time() - tt), "s")
            # ---- pass 2: unoccluded segmentation (environment, walls, clutter hidden)
            hid = env_top + [ob for o, ob, _ in placed if o["role"] in ("wall", "clutter")]
            for p in hid:
                pr = p.GetPrim() if hasattr(p, "GetPrim") else p
                if pr.IsA(UsdGeom.Imageable):
                    UsdGeom.Imageable(pr).MakeInvisible()
            settle(5)
            for i in idx:
                s = i * float(t["step"])
                cxy = np.array([px, py]) + s * fv
                set_cam(cxy[0], cxy[1], psi)
                rep.orchestrator.step(rt_subframes=1)
                segd = A["instance_id_segmentation"].get_data()
                st = seg_stats(segd)
                if segsel:
                    masks[i]["unocc"] = obj_masks(segd)
                for w in track:
                    px_, bb, _ = st[w["oid"]]
                    r = gt[(i, w["oid"])]
                    r["unocc_px"] = round(px_ * SC * SC, 2)
                    r["unocc_p"] = round(math.sqrt((bb[2] - bb[0]) * (bb[3] - bb[1])) * SC, 3) if bb is not None else 0.0
                    r["vis_frac"] = round(r["vis_px"] / r["unocc_px"], 4) if r["unocc_px"] > 0 else 0.0
            for p in hid:
                pr = p.GetPrim() if hasattr(p, "GetPrim") else p
                if pr.IsA(UsdGeom.Imageable):
                    UsdGeom.Imageable(pr).MakeVisible()
            if segsel:                                  # review diagnostics: masks + unrounded counts
                (od / "masks").mkdir(exist_ok=True)
                mrows = []
                for i in idx:
                    for w in track:
                        mv, ids = masks[i]["vis"][w["oid"]]
                        mu, _ = masks[i]["unocc"][w["oid"]]
                        if not mu.any():
                            continue
                        for nm, m in (("vis", mv), ("unocc", mu)):
                            Image.fromarray((m * 255).astype(np.uint8)).resize((IW, IH), Image.NEAREST).save(
                                od / "masks" / f"f{i:04d}_{w['oid']}_{nm}.png")
                        mrows.append(dict(traj=tid, frame=i, oid=w["oid"], role=w["role"], instance_ids=";".join(
                            map(str, ids)), vis_px_raw=int(mv.sum()), unocc_px_raw=int(mu.sum()),
                            vis_frac_raw=float(mv.sum() / mu.sum()), vis_px_448=float(mv.sum() * SC * SC)))
                with open(od / "masks" / "mask_stats.csv", "w", newline="") as fh:
                    if mrows:
                        wr = csv.DictWriter(fh, fieldnames=list(mrows[0].keys()))
                        wr.writeheader()
                        wr.writerows(mrows)
            with open(od / "frames.csv", "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(frames[0].keys()))
                wr.writeheader()
                wr.writerows(frames)
            rows = list(gt.values())
            with open(od / "objects_gt.csv", "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                wr.writeheader()
                wr.writerows(rows)
            json.dump(dict(traj=dict(t), corridor=dict(x=px, y=py, yaw=psi, sightline_beyond=ext, need=need),
                           floor_z=fz, camera=dict(fx=FX, fy=FY, cx=CX, cy=CY, w=W, h=H, height=CAM_H, pitch=CAM_PITCH,
                                                   crop=list(CROP), input=[IW, IH], resize="PIL.BILINEAR",
                                                   subframes=a.subframes),
                           frames=n, objects=world, hidden_target_confound=len(groups["hide"]),
                           clutter_props_active=len(groups["clean"]) if clutter else 0),
                      open(od / "meta.json", "w"), indent=1)
            if not a.frames and not segsel:
                (od / "done").touch()
            say("DONE", tid, n, "frames", round(time.time() - tt), "s")
            stage.RemovePrim("/World/seqobj")
            settle(5)
    log.close()
    app.close()


if __name__ == "__main__":
    main()

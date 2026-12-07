r"""Obs. 1.3 renderer (Isaac Sim 6, headless): coloured real-object assets at controlled physical size, distance,
yaw and lighting in Isaac Sim environment scenes, seen through a ZED Mini-like pinhole camera.

Run with the Isaac Sim python (conda env env_isaacsim):
    OMNI_KIT_ACCEPT_EULA=YES ~/miniconda3/envs/env_isaacsim/bin/python exps/obs13_render.py --design data/obs13/design_<phase>.csv

Camera (recorded per image in render_meta.csv; nominal, NOT a calibrated ZED Mini - no ZED Mini calibration file is on
the Jetson, its 8 files are ZED 2/2i with ~120 mm baseline):
    ZED Mini datasheet, HD720 left image 1280 x 720, HFOV 90 deg / VFOV 60 deg -> pinhole fx = fy = 640 px,
    cx = 640, cy = 360, rectified (no distortion). Height CAM_H above the floor, pitch CAM_PITCH (down).
Preprocessing to the VLM input (identical for every image): centre crop 4:3 (x 160..1119, 960 x 720) -> PIL
BILINEAR resize to 448 x 336 (the Jetson runner's resize, exps/vlm_bench.py VlmRunner.image). Effective focal length in
the input: f448 = 640 * 448 / 960 = 298.67 px; HFOV of the input 73.74 deg, VFOV 58.72 deg.

Per design row: the scene is loaded once per scene; props whose names match the target categories are deactivated
(so a hard-negative colour query cannot be true by another chair / box / toolbox in the scene); camera stations are
sampled on the floor; for each object the station must show the floor at the target's position unobstructed (depth
of the empty scene) and the object must project fully inside the 4:3 crop. The target asset gets one solid
OmniPBR colour on every mesh (strongerThanDescendants binding), is scaled to its physical size, placed at distance D
on the floor along the camera heading (lateral offset l) with yaw relative to the camera. Ground truth bbox = the
tight box of the target's semantic-segmentation mask (visible pixels), mapped into the 448 x 336 input.
Outputs per image: data/obs13/full/<sid>.png (1280 x 720 render), data/obs13/images/<sid>.png (448 x 336 input),
data/obs13/mask/<sid>.png (target mask, 448 x 336) and one row of data/obs13/render_meta.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import zlib
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "obs13"
W, H = 1280, 720
FX = FY = 640.0
CX, CY = 640.0, 360.0
CROP = (160, 0, 1120, 720)
IW, IH = 448, 336
SC = IW / (CROP[2] - CROP[0])                      # 0.46667
CAM_H = 1.0
CAM_PITCH = -10.0
COLOURS = {"red": (0.70, 0.03, 0.03), "blue": (0.03, 0.12, 0.70), "green": (0.04, 0.45, 0.08),
           "yellow": (0.85, 0.68, 0.03), "white": (0.85, 0.85, 0.85), "black": (0.025, 0.025, 0.025)}
HIDE = re.compile(r"chair|box|tool|kit|crate|carton|case|stool|bench|seat|sofa|couch|armchair", re.I)
SCENES = {"warehouse": "/Isaac/Environments/Simple_Warehouse/full_warehouse.usd",
          "office": "/Isaac/Environments/Office/office.usd",
          "hospital": "/Isaac/Environments/Hospital/hospital.usd",
          "room": "/Isaac/Environments/Simple_Room/simple_room.usd"}


def cam_axes(yaw_deg, pitch_deg):
    import numpy as np
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    f = np.array([math.cos(y) * math.cos(p), math.sin(y) * math.cos(p), math.sin(p)])
    r = np.array([math.sin(y), -math.cos(y), 0.0])
    u = np.cross(r, f)
    return f, r, u


def project(P, C, yaw, pitch):
    """World points (N,3) -> pixel (u, v) in the 1280 x 720 render and camera depth z."""
    import numpy as np
    f, r, u = cam_axes(yaw, pitch)
    d = np.atleast_2d(P) - C
    z = d @ f
    return CX + FX * (d @ r) / z, CY - FY * (d @ u) / z, z


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--stations", type=int, default=80)
    ap.add_argument("--subframes", type=int, default=24)
    ap.add_argument("--out", default=str(OUT), help="output dir (default data/obs13; use a scratch dir for tests)")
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
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    root = get_assets_root_path()
    design = list(csv.DictReader(open(a.design)))
    for d in ("full", "images", "mask"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    meta_p = OUT / "render_meta.csv"
    done = set()
    if meta_p.exists():
        done = {r["sid"] for r in csv.DictReader(open(meta_p))}
    log = open(OUT / "render_log.txt", "a")

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        log.write(time.strftime("%H:%M:%S ") + s + "\n")
        log.flush()

    def settle(n=10):
        for _ in range(n):
            app.update()

    by_scene = {}
    for r in design:
        if r["sid"] not in done:
            by_scene.setdefault(r["scene"], []).append(r)
    fields = None
    for scene, rows in by_scene.items():
        say("scene", scene, len(rows), "images")
        open_stage(root + SCENES[scene])
        settle(80)
        stage = omni.usd.get_context().get_stage()
        hidden = []
        for p in stage.Traverse():
            ps = p.GetPath().pathString
            if p.IsActive() and HIDE.search(p.GetName()) and ps.count("/") >= 2 and not ps.startswith("/Render") \
                    and not ps.startswith("/World/target") and p.IsA(UsdGeom.Imageable):
                hidden.append(p.GetPath())
        hidden = [h for h in hidden if not any(h != o and h.HasPrefix(o) for o in hidden)]   # outermost only
        for path in hidden:
            pr = stage.GetPrimAtPath(path)
            if pr and pr.IsValid():
                pr.SetActive(False)
        say("deactivated", len(hidden), "props matching", HIDE.pattern)
        lights = []
        for p in stage.Traverse():
            if p.HasAPI(UsdLux.LightAPI) or "Light" in p.GetTypeName():
                at = UsdLux.LightAPI(p).GetIntensityAttr()
                if at and at.Get() is not None:
                    lights.append((at, float(at.Get())))
        say("lights", len(lights))
        # camera + annotators
        cam = UsdGeom.Camera.Define(stage, "/World/zedcam")
        ap_mm = 20.955
        cam.CreateHorizontalApertureAttr(ap_mm)
        cam.CreateVerticalApertureAttr(ap_mm * H / W)
        cam.CreateFocalLengthAttr(FX * ap_mm / W)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 300.0))

        def set_cam(x, y, yaw):
            xf = UsdGeom.Xformable(cam.GetPrim())
            xf.ClearXformOpOrder()
            m = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90) * Gf.Rotation(Gf.Vec3d(0, 0, 1), -90))
            m = m * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 1, 0), -CAM_PITCH)) \
                * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw))
            m.SetTranslateOnly(Gf.Vec3d(x, y, CAM_H))
            xf.AddTransformOp().Set(m)

        rp = rep.create.render_product("/World/zedcam", (W, H))
        A = {k: rep.AnnotatorRegistry.get_annotator(k) for k in ("rgb", "distance_to_image_plane", "instance_id_segmentation")}
        for x in A.values():
            x.attach(rp)
        omni.kit.commands.execute("CreateMdlMaterialPrim", mtl_url="OmniPBR.mdl", mtl_name="OmniPBR",
                                  mtl_path="/World/Looks/tcolor")
        mat = UsdShade.Material(stage.GetPrimAtPath("/World/Looks/tcolor"))
        sh = UsdShade.Shader(stage.GetPrimAtPath("/World/Looks/tcolor/Shader"))
        col_in = sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f)
        sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.55)

        # scene bounds -> station survey (empty scene: no target yet)
        bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
            stage.GetPseudoRoot()).ComputeAlignedRange()
        lo, hi = bb.GetMin(), bb.GetMax()
        rng = np.random.default_rng(zlib.crc32(scene.encode()))
        stations = []
        tries = 0
        while len(stations) < a.stations and tries < a.stations * 12:
            tries += 1
            x, y = rng.uniform(lo[0] + 1, hi[0] - 1), rng.uniform(lo[1] + 1, hi[1] - 1)
            yaw = float(rng.uniform(0, 360))
            set_cam(x, y, yaw)
            rep.orchestrator.step(rt_subframes=1)
            dep = A["distance_to_image_plane"].get_data()
            C = np.array([x, y, CAM_H])
            # free floor distance along the heading: floor points at 0.8 .. 40 m must show the expected depth
            f, _, _ = cam_axes(yaw, CAM_PITCH)
            free = 0.0
            for D in np.arange(0.8, 40.01, 0.2):
                G = np.array([x + D * math.cos(math.radians(yaw)), y + D * math.sin(math.radians(yaw)), 0.0])
                u, v, z = project(G, C, yaw, CAM_PITCH)
                u, v, z = float(u[0]), float(v[0]), float(z[0])
                if not (CROP[0] <= u < CROP[2] and 0 <= v < H) or z <= 0:
                    if D < 2.0:
                        continue               # floor right below the crop's lower edge
                    break
                m = dep[int(v), int(u)]
                if not np.isfinite(m) or abs(m - z) > 0.03 * z + 0.05:
                    break
                free = D
            if free >= 3.0:
                stations.append(dict(x=x, y=y, yaw=yaw, free=free, depth=dep.copy()))
        say("stations", len(stations), "of", tries, "free-dist median",
            round(float(np.median([s["free"] for s in stations])), 1) if stations else 0)
        use = {i: 0 for i in range(len(stations))}

        asset_cache = {}
        for r in rows:
            sid = r["sid"]
            url = root + r["asset"]
            tp = f"/World/target_{sid}"
            outer = UsdGeom.Xform.Define(stage, tp)
            inner = add_reference_to_stage(url, tp + "/geom")
            settle(20)
            # unit / up-axis correction of the referenced asset
            ast = asset_cache.get(url)
            if ast is None:
                s2 = Usd.Stage.Open(url)
                ast = (UsdGeom.GetStageMetersPerUnit(s2), UsdGeom.GetStageUpAxis(s2))
                asset_cache[url] = ast
            mpu, up = ast
            xi = UsdGeom.XformCommonAPI(inner)
            if up == "Y":
                xi.SetRotate(Gf.Vec3f(90, 0, 0))
            k_unit = mpu / UsdGeom.GetStageMetersPerUnit(stage)
            xi.SetScale(Gf.Vec3f(k_unit, k_unit, k_unit))
            settle(2)
            bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
            b0 = bc.ComputeWorldBound(outer.GetPrim()).ComputeAlignedRange()
            dims0 = np.array(b0.GetMax() - b0.GetMin())
            # scale so that the characteristic size matches the design (size_ref: 'height' or 'max')
            ref = dims0[2] if r["size_ref"] == "height" else dims0.max()
            k = float(r["size_m"]) / ref
            ctr0 = np.array(b0.GetMin() + b0.GetMax()) / 2
            add_labels(outer.GetPrim(), labels=["target"], instance_name="class")
            add_labels(inner, labels=["target"], instance_name="class")
            for p in Usd.PrimRange(outer.GetPrim()):
                if p.IsA(UsdGeom.Gprim):
                    UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
            col_in.Set(Gf.Vec3f(*COLOURS[r["colour"]]))
            dims = dims0 * k
            yaw_rel = float(r["yaw_rel"])
            # distance from the target pixel size (approximate frontal projection; the measured size is recorded)
            ar = math.radians(yaw_rel)
            w_proj = abs(dims[0] * math.cos(ar)) + abs(dims[1] * math.sin(ar))
            S_front = math.sqrt(w_proj * dims[2])
            D = FX * SC * S_front / float(r["p_target"])
            placed = None
            order = sorted(use, key=lambda i: (use[i], rng.random()))
            for si in order:
                st = stations[si]
                if st["free"] < D + dims.max() / 2 + 0.3:
                    continue
                C = np.array([st["x"], st["y"], CAM_H])
                hd = math.radians(st["yaw"])
                lat = float(r["lateral"]) * D * math.tan(math.radians(73.74 / 2)) * 0.8
                G = np.array([st["x"] + D * math.cos(hd) + lat * math.sin(hd),
                              st["y"] + D * math.sin(hd) - lat * math.cos(hd), 0.0])
                yaw_obj = st["yaw"] + 180.0 + yaw_rel
                # 8 corners of the placed box (object frame centred on footprint, rotated by yaw_obj)
                cz = np.array([[sx * dims[0] / 2, sy * dims[1] / 2, sz * dims[2]] for sx in (-1, 1) for sy in (-1, 1)
                               for sz in (0, 1)])
                c, s = math.cos(math.radians(yaw_obj)), math.sin(math.radians(yaw_obj))
                Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                Pw = cz @ Rz.T + G
                u, v, z = project(Pw, C, st["yaw"], CAM_PITCH)
                if (z <= 0.2).any() or u.min() < CROP[0] + 3 or u.max() > CROP[2] - 4 or v.min() < 3 or v.max() > H - 4:
                    continue
                x0, x1, y0, y1 = int(u.min()), int(math.ceil(u.max())), int(v.min()), int(math.ceil(v.max()))
                reg = st["depth"][y0:y1 + 1, x0:x1 + 1]
                ug, vg, zg = project(G, C, st["yaw"], CAM_PITCH)
                mg = st["depth"][int(min(H - 1, vg[0])), int(min(W - 1, ug[0]))]
                if not np.isfinite(mg) or abs(mg - zg[0]) > 0.03 * zg[0] + 0.05:
                    continue                   # floor at the target position not visible / not at z = 0
                if np.nanmin(np.where(np.isfinite(reg), reg, np.inf)) < z.min() - (0.05 * z.min() + 0.15):
                    continue                   # something in front of the target
                placed = (si, st, C, G, yaw_obj, (x0, y0, x1, y1))
                break
            if placed is None:
                say("SKIP", sid, "no station for D =", round(D, 2), "p_target", r["p_target"], "size", r["size_m"])
                stage.RemovePrim(tp)
                continue
            si, st, C, G, yaw_obj, pbox = placed
            use[si] += 1
            xo = UsdGeom.XformCommonAPI(outer)
            xo.SetScale(Gf.Vec3f(k, k, k))
            # footprint centre of the scaled asset to G, bottom on the floor
            xo.SetRotate(Gf.Vec3f(0, 0, yaw_obj))
            off = np.array([ctr0[0], ctr0[1], b0.GetMin()[2]]) * k
            c, s = math.cos(math.radians(yaw_obj)), math.sin(math.radians(yaw_obj))
            off = np.array([c * off[0] - s * off[1], s * off[0] + c * off[1], off[2]])
            xo.SetTranslate(Gf.Vec3d(*(G - off)))
            light_k = float(r["light"])
            for at, v0 in lights:
                at.Set(v0 * light_k)
            set_cam(st["x"], st["y"], st["yaw"])
            settle(3)
            rep.orchestrator.step(rt_subframes=a.subframes)
            rgb = A["rgb"].get_data()[..., :3]
            seg = A["instance_id_segmentation"].get_data()
            ids = [int(i) for i, path in seg["info"]["idToLabels"].items() if str(path).startswith(tp + "/") or str(path) == tp]
            mask = np.isin(seg["data"], ids)
            for at, v0 in lights:
                at.Set(v0)
            full = Image.fromarray(rgb)
            full.save(OUT / "full" / f"{sid}.png")
            inp = full.crop(CROP).resize((IW, IH), Image.BILINEAR)
            inp.save(OUT / "images" / f"{sid}.png")
            m448 = Image.fromarray((mask * 255).astype(np.uint8)).crop(CROP).resize((IW, IH), Image.BILINEAR)
            m448.save(OUT / "mask" / f"{sid}.png")
            ys, xs = np.where(mask)
            if len(xs) == 0:
                say("EMPTY-MASK", sid)
                stage.RemovePrim(tp)
                continue
            bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            bw, bh = (bx1 - bx0) * SC, (by1 - by0) * SC
            truncated = bx0 <= CROP[0] or bx1 >= CROP[2] or by0 <= 0 or by1 >= H
            in_crop = mask[:, CROP[0]:CROP[2]].sum()
            pb = pbox
            pa = max(1.0, (pb[2] - pb[0]) * (pb[3] - pb[1]))
            dist = float(np.linalg.norm(G[:2] - C[:2]))
            row = dict(r)
            row.update(dict(
                station=si, cam_x=round(st["x"], 3), cam_y=round(st["y"], 3), cam_z=CAM_H, cam_yaw=round(st["yaw"], 2),
                cam_pitch=CAM_PITCH, fx=FX, fy=FY, cx=CX, cy=CY, render_w=W, render_h=H, crop="160,0,1120,720",
                input_w=IW, input_h=IH, f_input=round(FX * SC, 3), resize="PIL.BILINEAR",
                obj_x=round(G[0], 3), obj_y=round(G[1], 3), obj_yaw=round(yaw_obj % 360, 2),
                dim_x=round(dims[0], 3), dim_y=round(dims[1], 3), dim_z=round(dims[2], 3), scale=round(k, 4),
                S_front=round(S_front, 4), D_design=round(D, 3), D=round(dist, 3),
                D_cam=round(float(np.linalg.norm(np.array([G[0], G[1], dims[2] / 2]) - C)), 3),
                bbox_x0=round((bx0 - CROP[0]) * SC, 2), bbox_y0=round(by0 * SC, 2),
                bbox_x1=round((bx1 - CROP[0]) * SC, 2), bbox_y1=round(by1 * SC, 2),
                bbox_w=round(bw, 2), bbox_h=round(bh, 2), p=round(math.sqrt(bw * bh), 3),
                mask_px=int(round(in_crop * SC * SC)), proj_box_area_full=round(pa, 1),
                visible_frac_of_projbox=round(float(len(xs)) / pa, 4), truncated=int(truncated),
                lights_scaled=len(lights), hidden_props=len(hidden)))
            new = not meta_p.exists()
            with open(meta_p, "a", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(row.keys()))
                if new:
                    wr.writeheader()
                wr.writerow(row)
            say("OK", sid, r["obj"], r["colour"], "D", round(dist, 2), "p", round(math.sqrt(bw * bh), 1),
                "target", r["p_target"])
            stage.RemovePrim(tp)
    log.close()
    app.close()


if __name__ == "__main__":
    main()

r"""Free-floor map of an Isaac Sim environment (for trajectory placement) + scene diagnostics.

Region = union of the prims whose path contains 'floor' (scene bounding boxes can include far background geometry:
office.usd's box is ~1064 x 677 m, which is why random station sampling found 0 stations); floor height = their
top surface. A camera looking straight down from floor + 1.5 m (90 deg FOV, footprint ~3 x 3 m) is stepped over the
region; distance_to_image_plane gives the height of the first surface under every pixel, binned to a `step` grid:
a cell is free if every sample in it is floor (|top - floor| < 0.06 m), i.e. nothing between 0.06 and 1.5 m above it.

    OMNI_KIT_ACCEPT_EULA=YES ~/miniconda3/envs/env_isaacsim/bin/python exps/obs13_scene_probe.py --scene office --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from obs13_render import SCENES  # noqa: E402


def floor_map(app, stage, step=0.25, probe_h=1.5, res=120, robust=False):
    import numpy as np
    import omni.replicator.core as rep
    from pxr import Gf, Usd, UsdGeom
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    fl = []
    for p in stage.Traverse():
        if p.IsA(UsdGeom.Gprim) and "floor" in p.GetPath().pathString.lower() and p.IsActive():
            r = bc.ComputeWorldBound(p).ComputeAlignedRange()
            lo, hi = np.array(r.GetMin()) * mpu, np.array(r.GetMax()) * mpu
            if (hi[0] - lo[0]) * (hi[1] - lo[1]) >= 1.0 and hi[2] - lo[2] < 0.5:
                fl.append((lo, hi))
    if fl:
        lo = np.min([a for a, _ in fl], axis=0)
        hi = np.max([b for _, b in fl], axis=0)
        fz = float(np.median([b[2] for _, b in fl]))
        if isinstance(robust, tuple):
            fz = robust[1]
        elif robust:
            # the median top of 'floor' prims can be a ceiling / table-like slab (simple_room: 1.41 m). Start from the
            # lowest floor top, look down from just above it, and take the modal visible surface height as the floor.
            fz = float(min(b[2] for _, b in fl))
    else:
        r = bc.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
        lo, hi = np.array(r.GetMin()) * mpu, np.array(r.GetMax()) * mpu
        fz = float(lo[2])
    cam = UsdGeom.Camera.Define(stage, "/World/probecam")
    ap_mm = 20.0
    cam.CreateHorizontalApertureAttr(ap_mm)
    cam.CreateVerticalApertureAttr(ap_mm)
    cam.CreateFocalLengthAttr(ap_mm / 2)                    # 90 deg FOV
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1e5))
    rp = rep.create.render_product("/World/probecam", (res, res))
    dep = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    dep.attach(rp)
    xs = np.arange(lo[0] + step / 2, hi[0], step)
    ys = np.arange(lo[1] + step / 2, hi[1], step)
    top = np.full((len(xs), len(ys)), -np.inf)
    seen = np.zeros((len(xs), len(ys)), bool)
    h = probe_h
    half = h * 0.95                                         # footprint half-width used (avoid the extreme border)
    f = res / 2.0                                           # focal in px (90 deg)
    uu, vv = np.meshgrid(np.arange(res) + 0.5, np.arange(res) + 0.5)
    dx, dy = (uu - res / 2) / f * h, -(vv - res / 2) / f * h
    xf = UsdGeom.Xformable(cam.GetPrim())
    for cx in np.arange(lo[0] + half, hi[0] + half, 2 * half):
        for cy in np.arange(lo[1] + half, hi[1] + half, 2 * half):
            xf.ClearXformOpOrder()
            xf.AddTransformOp().Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(cx / mpu, cy / mpu, (fz + h) / mpu)))
            rep.orchestrator.step(rt_subframes=1)
            d = dep.get_data() * mpu
            ok = np.isfinite(d) & (d > 0) & (np.abs(dx) <= half) & (np.abs(dy) <= half)
            tz = np.where(ok, fz + h - d, fz + h)               # no hit -> treat as blocked (hole / outside)
            gi = np.floor((cx + dx - lo[0]) / step).astype(int)
            gj = np.floor((cy + dy - lo[1]) / step).astype(int)
            m = (np.abs(dx) <= half) & (np.abs(dy) <= half) & (gi >= 0) & (gi < len(xs)) & (gj >= 0) & (gj < len(ys))
            np.maximum.at(top, (gi[m], gj[m]), tz[m])
            seen[gi[m], gj[m]] = True
    top[~seen] = np.nan
    if robust:
        v = top[np.isfinite(top)]
        hist, edges = np.histogram(v, bins=np.arange(v.min() - 0.01, v.max() + 0.03, 0.02))
        fz_m = float((edges[hist.argmax()] + edges[hist.argmax() + 1]) / 2)
        if abs(fz_m - fz) > 0.02:                       # re-map from the modal floor height
            stage.RemovePrim("/World/probecam")
            return floor_map(app, stage, step, probe_h, res, robust=("fz", fz_m))
    stage.RemovePrim("/World/probecam")
    free = np.abs(top - fz) < 0.06
    return dict(x=xs, y=ys, top_z=top, free=free, floor_z=fz, lo=lo, hi=hi, n_floor_prims=len(fl))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--robust-floor", action="store_true", help="modal visible floor height (needed for simple_room)")
    ap.add_argument("--hide", default="", help="regex of top-level prim names to deactivate before mapping "
                    "(must match the render's per-phase hide list), e.g. '^table_low'")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. _notable")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})
    import numpy as np
    import omni.usd
    from isaacsim.core.utils.stage import open_stage
    from isaacsim.storage.native import get_assets_root_path
    from pxr import Usd, UsdGeom

    open_stage(get_assets_root_path() + SCENES.get(a.scene, a.scene))
    for _ in range(80):
        app.update()
    stage = omni.usd.get_context().get_stage()
    hidden = []
    if a.hide:
        import re
        rx = re.compile(a.hide)
        paths = [p.GetPath() for p in stage.Traverse() if rx.search(p.GetName())]
        paths = [h for h in paths if not any(h != o and h.HasPrefix(o) for o in paths)]
        for h in paths:
            stage.GetPrimAtPath(h).SetActive(False)
            hidden.append(h.pathString)
        for _ in range(20):
            app.update()
    t_load = time.time() - t0
    mpu, up = UsdGeom.GetStageMetersPerUnit(stage), UsdGeom.GetStageUpAxis(stage)
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
        stage.GetPseudoRoot()).ComputeAlignedRange()
    M = floor_map(app, stage, a.step, robust=a.robust_floor)
    fr = M["free"]
    res = dict(scene=a.scene, meters_per_unit=mpu, up_axis=up, load_s=round(t_load),
               scene_bbox_m=[list(np.round(np.array(bb.GetMin()) * mpu, 1)), list(np.round(np.array(bb.GetMax()) * mpu, 1))],
               floor_prims=M["n_floor_prims"], floor_z=M["floor_z"], region_lo=M["lo"].round(2).tolist(),
               region_hi=M["hi"].round(2).tolist(), cells=int(fr.size), free_cells=int(fr.sum()),
               free_area_m2=round(float(fr.sum()) * a.step ** 2, 1), map_s=round(time.time() - t0 - t_load),
               robust_floor=a.robust_floor, hidden_prims=hidden)
    np.savez(out / f"floormap_{a.scene}{a.tag}.npz", **{k: v for k, v in M.items()})
    json.dump(res, open(out / f"probe_{a.scene}{a.tag}.json", "w"), indent=1)
    print(json.dumps(res), flush=True)
    app.close()


if __name__ == "__main__":
    main()

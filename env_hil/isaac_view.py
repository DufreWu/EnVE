"""Isaac Sim live view of the closed loop (run with the env_isaacsim python).

The scenario's USD is rebuilt from its YAML with the current parameters (build_usd.build), a
differential-drive robot with the front RGB camera is added, and every episode is shown live:
    - the robot follows the pose of env_hil.sim (kinematics, speed profile and safe-stop rule stay in
      the 60/20/10 Hz loop there; Isaac Sim renders, physics is not stepped)
    - the front camera images the VLM receives are rendered by Isaac Sim (RTX) at the camera rate
    - decision boundary (red) / trigger (blue) lines of the target route on the floor (window only:
      they are visible to the front camera too; headless runs leave them out so the VLM input stays
      clean), the driven trail, and a panel with speed, distance to the boundary, VLM query / answer
      and energy
Views: chase (default), top, robot (front camera). The viewport camera can also be switched in the GUI.

  ~/miniconda3/envs/env_isaacsim/bin/python env_hil/run_case.py --scenario cross --show isaac
"""
import time
from pathlib import Path

import numpy as np

from env_hil.config import image_size

SCENES = Path(__file__).resolve().parent / "scenes"


class IsaacViewer:
    def __init__(self, cfg, view="chase", headless=False, render_hz=30.0, markers=None):
        from isaacsim import SimulationApp

        self.app = SimulationApp({"headless": headless, "width": 1600, "height": 900,
                                  "window_width": 1920, "window_height": 1080})
        import omni.replicator.core as rep
        import omni.usd

        self.rep, self.ctx = rep, omni.usd.get_context()
        self.headless, self.view, self.render_hz = headless, view, render_hz
        self.markers = (not headless) if markers is None else markers
        self.ui = None
        self.annot = self.rp = None

    # ---- scene ---------------------------------------------------------------------------------------
    def reset(self, scn, cfg):
        """Build and open the scenario's stage, add the robot, cameras and markers."""
        from pxr import Gf, UsdGeom, UsdLux

        from env_hil.build_usd import build

        self.scn, self.cfg = scn, cfg
        out = build(scn, SCENES / "_view" / f"{scn.key}.usda")
        if self.annot is not None:
            self.annot.detach()
            self.rp.destroy()
        self.ctx.open_stage(str(out))
        for _ in range(5):
            self.app.update()
        st = self.stage = self.ctx.get_stage()

        UsdLux.DomeLight.Define(st, "/World/Light/Dome").CreateIntensityAttr(150)
        sun = UsdLux.DistantLight.Define(st, "/World/Light/Sun")
        sun.CreateIntensityAttr(700)
        sun.CreateAngleAttr(1.0)
        UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(35, 20, 0))
        if self.markers:                             # boundary / trigger lines of the target route
            on_route = {n.id for n, *_ in scn.boundaries(cfg["D_safe"])}
            for p in st.GetPrimAtPath("/World/Task/Decisions").GetChildren():
                if p.GetCustomData().get("node") in on_route:
                    UsdGeom.Imageable(p).CreatePurposeAttr(UsdGeom.Tokens.default_)
            for p in st.GetPrimAtPath("/World/Task/Routes").GetChildren():
                if p.GetName() == "to_" + scn.target:
                    UsdGeom.Imageable(p).CreatePurposeAttr(UsdGeom.Tokens.default_)

        self._robot(st, cfg)
        cam = cfg["camera"]
        self.W, self.H = image_size(cfg)
        self.rp = self.rep.create.render_product(self.cam_path, (self.W, self.H))
        self.annot = self.rep.AnnotatorRegistry.get_annotator("rgb")
        self.annot.attach([self.rp])

        self.chase = UsdGeom.Camera.Define(st, "/World/Viewer/Chase")
        self.chase.CreateFocalLengthAttr(18.0)
        self.chase.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000))
        self.chase_op = UsdGeom.Xformable(self.chase).AddTransformOp()
        self.top = UsdGeom.Camera.Define(st, "/World/Viewer/Top")
        fr = np.array(scn.free)
        cx, cy = (fr[:, 0].min() + fr[:, 2].max()) / 2, (fr[:, 1].min() + fr[:, 3].max()) / 2
        span = max(fr[:, 2].max() - fr[:, 0].min(), (fr[:, 3].max() - fr[:, 1].min()) * 16 / 9)
        self.top.CreateFocalLengthAttr(18.0)
        self.top.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000))
        UsdGeom.XformCommonAPI(self.top).SetTranslate(Gf.Vec3d(cx, cy, 1.15 * span * 18.0 / 20.955))
        self.trail = UsdGeom.BasisCurves.Define(st, "/World/Viewer/Trail")
        self.trail.CreateTypeAttr(UsdGeom.Tokens.linear)
        self.trail.CreateWidthsAttr([0.06])
        self.trail.CreateDisplayColorAttr([Gf.Vec3f(0.18, 0.48, 0.33)])
        self.trail_pts, self.t_trail = [], -1.0

        if not self.headless:
            from omni.kit.viewport.utility import get_active_viewport

            vp = get_active_viewport()
            vp.camera_path = {"top": "/World/Viewer/Top", "robot": self.cam_path}.get(self.view, "/World/Viewer/Chase")
            self._panel()
        self.t_render, self.wall_last = -1.0, time.monotonic()
        x, y = scn.start
        self._pose(x, y, scn.start_heading)
        for _ in range(10):                           # let RTX settle (textures, lights)
            self.app.update()

    def _robot(self, st, cfg):
        """Simple differential-drive body: base, two wheels, caster, mast, camera head; camera looks along +x."""
        from pxr import Gf, UsdGeom

        rb, cam = cfg["robot"], cfg["camera"]
        R, track, h = float(rb["radius"]), float(rb["track"]), float(cam["height"])
        self.robot = UsdGeom.Xform.Define(st, "/World/Robot")
        self.robot_t = self.robot.AddTranslateOp()
        self.robot_r = self.robot.AddRotateZOp()

        def part(kind, path, t, s, color, axis=None, r=None, hgt=None):
            g = getattr(UsdGeom, kind).Define(st, "/World/Robot/" + path)
            if kind == "Cylinder":
                g.CreateRadiusAttr(r)
                g.CreateHeightAttr(hgt)
                g.CreateAxisAttr(axis or "Z")
            elif kind == "Sphere":
                g.CreateRadiusAttr(r)
            else:
                g.CreateSizeAttr(1.0)
            x = UsdGeom.Xformable(g)
            x.AddTranslateOp().Set(Gf.Vec3d(*t))
            if s is not None:
                x.AddScaleOp().Set(Gf.Vec3f(*s))
            g.CreateDisplayColorAttr([Gf.Vec3f(*color)])

        part("Cylinder", "Base", (0, 0, 0.13), None, (0.32, 0.48, 0.60), r=R, hgt=0.12)
        for side, y in (("L", track / 2), ("R", -track / 2)):
            part("Cylinder", "Wheel" + side, (0, y, 0.08), None, (0.1, 0.1, 0.1), axis="Y", r=0.08, hgt=0.05)
        part("Sphere", "Caster", (-0.7 * R, 0, 0.03), None, (0.2, 0.2, 0.2), r=0.03)
        part("Cube", "Mast", (-0.02, 0, (0.19 + h) / 2), (0.04, 0.04, h - 0.19), (0.75, 0.75, 0.78))
        part("Cube", "Head", (0.0, 0, h), (0.08, 0.16, 0.07), (0.15, 0.15, 0.18))
        part("Cube", "Front", (0.75 * R, 0, 0.2), (0.06, 0.12, 0.02), (0.95, 0.55, 0.15))

        self.cam_path = "/World/Robot/FrontCam"
        c = UsdGeom.Camera.Define(st, self.cam_path)
        ap = 20.955
        c.CreateHorizontalApertureAttr(ap)
        c.CreateVerticalApertureAttr(ap * 3 / 4)
        c.CreateFocalLengthAttr(ap / 2 / np.tan(np.radians(cam["fov_deg"]) / 2))
        c.CreateClippingRangeAttr(Gf.Vec2f(0.02, 1000))
        x = UsdGeom.XformCommonAPI(c)
        x.SetTranslate(Gf.Vec3d(0.05, 0, h))
        x.SetRotate(Gf.Vec3f(90, 0, -90))             # USD camera looks down -Z with +Y up -> look +X, Z up

    def _panel(self):
        import omni.ui as ui

        self.win = ui.Window("EnVE closed loop", width=430, height=560)
        with self.win.frame:
            with ui.VStack(spacing=4):
                self.lbl = ui.Label("", word_wrap=True, height=250, style={"font_size": 17})
                ui.Label("VLM input (last query):", height=20)
                self.img_prov = ui.ByteImageProvider()
                ui.ImageWithProvider(self.img_prov, width=400, height=300)
        self.ui = ui

    # ---- per step --------------------------------------------------------------------------------------
    def _pose(self, x, y, th):
        from pxr import Gf

        self.robot_t.Set(Gf.Vec3d(float(x), float(y), 0.0))
        self.robot_r.Set(float(np.degrees(th)))
        if self.view == "chase":
            hd = np.array([np.cos(th), np.sin(th)])
            eye = np.array([x, y]) - 3.2 * hd
            tgt = np.array([x, y]) + 2.0 * hd
            m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(eye[0], eye[1], 2.6), Gf.Vec3d(tgt[0], tgt[1], 0.4),
                                        Gf.Vec3d(0, 0, 1))
            self.chase_op.Set(m.GetInverse())

    def capture(self, t, x, y, th):
        """Front camera image at this pose (Isaac Sim render), HxWx3 uint8."""
        self._pose(x, y, th)
        self.app.update()
        self.rep.orchestrator.step(rt_subframes=1, pause_timeline=False)
        im = np.asarray(self.annot.get_data())[..., :3].copy()
        self.t_render = t
        return im

    def update(self, t, x, y, th, v, info):
        if not self.app.is_running():
            return False
        if t - self.t_render < 1.0 / self.render_hz:
            return True
        from pxr import Gf

        self._pose(x, y, th)
        if t - self.t_trail >= 0.2:
            self.trail_pts.append(Gf.Vec3f(float(x), float(y), 0.03))
            if len(self.trail_pts) > 1:
                self.trail.CreatePointsAttr(self.trail_pts)
                self.trail.CreateCurveVertexCountsAttr([len(self.trail_pts)])
            self.t_trail = t
        if self.ui is not None:
            self._text(t, v, info)
        self.app.update()
        self.t_render = t
        return True

    def _text(self, t, v, info, outcome=None):
        scn, cfg = self.scn, self.cfg
        lines = [f"{scn.name}:  \"{scn.instruction}\"",
                 f"v = {v:.2f} / {cfg['speed']} m/s   D_safe = {cfg['D_safe']} m   w = {cfg['corridor_width']} m",
                 f"t = {t:6.2f} s   distance {info['dist']:.1f} m"]
        if info["node"] is not None:
            lines.append(f"decision {info['node']}: boundary in {info['gap']:.2f} m"
                         + ("   BRAKING" if info["braking"] else ""))
        elif info["goal"]:
            lines.append(f"heading to {info['goal']}")
        q = info["pending"]
        if q is not None:
            lines.append(f"VLM thinking ... {t - q.t_send:.2f} s")
        for q in info["queries"]:
            if q.answer is not None or np.isfinite(q.latency):
                ok = "ok" if q.answer == q.truth else f"WRONG (correct {q.truth})"
                lines.append(f"  {q.node}: {q.answer} after {q.latency:.2f} s  {ok}")
        lines.append(f"energy: VLM {info['e_req']:.1f} J   motors {info['e_mech']:.1f} J")
        if outcome:
            lines.append(f"\n==> {outcome}")
        self.lbl.text = "\n".join(lines)
        if len(info["queries"]) != getattr(self, "_n_shown", 0) and getattr(self, "last_input", None) is not None:
            self._show_image(self.last_input)
            self._n_shown = len(info["queries"])

    def _show_image(self, im):
        rgba = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
        h, w = rgba.shape[:2]
        try:
            self.img_prov.set_data_array(rgba, [w, h])
        except Exception:
            self.img_prov.set_bytes_data(rgba.flatten().tolist(), [w, h])

    def finish(self, ep, hold_s=2.0):
        """Show the outcome; keep rendering hold_s seconds."""
        if self.ui is not None:
            info = dict(node=None, goal=ep.goal, gap=np.nan, braking=False, pending=None, queries=ep.queries,
                        e_mech=ep.e_mech, e_req=ep.e_req, dist=ep.dist)
            self._text(ep.t_total, 0.0, info, f"{ep.outcome}  ({ep.e_total:.0f} J, {ep.j_per_m:.1f} J/m)")
        t0 = time.monotonic()
        while self.app.is_running() and time.monotonic() - t0 < hold_s:
            self.app.update()

    def hold(self):
        """Keep the window open until it is closed."""
        while not self.headless and self.app.is_running():
            self.app.update()

    def close(self):
        self.app.close()


class InputTap:
    """Wraps a VLM backend so the viewer can show the frames of each query."""

    def __init__(self, vlm, viewer):
        self.vlm, self.viewer = vlm, viewer

    def query(self, scn, node, images=None):
        if images:
            self.viewer.last_input = images[-1]
        return self.vlm.query(scn, node, images)

    def __getattr__(self, k):
        return getattr(self.vlm, k)

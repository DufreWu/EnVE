"""Build the USD scene of each scenario from its YAML (same source as the 2-D closed loop).

Needs the USD Python bindings (pxr); in this setup they come with Isaac Sim:
  ~/miniconda3/envs/env_isaacsim/bin/python env_hil/build_usd.py --all
  ~/miniconda3/envs/env_isaacsim/bin/python env_hil/build_usd.py --scenario warehouse --set corridor_width=3 D_safe=10
  ~/miniconda3/envs/env_isaacsim/bin/python env_hil/build_usd.py --routes 'office_*'    # generated routes

Writes env_hil/scenes/<key>.usda (+ textures/ for the sign texts). Units: metres, Z up.
    /World/Floor, /World/Walls/*        static colliders
    /World/Objects/<name>               boxes from `objects`; floor-standing ones collide, hanging ones don't;
                                        text is a textured quad on the two large faces
    /World/Task                         customData: instruction, target, goals, corridor width, D_safe,
                                        actions, decision nodes
      Start                             robot start pose (translate + yaw)
      Decisions/d<i>_Boundary|Trigger   guide lines (not rendered) of every decision node
      Routes/to_<goal>                  guide curves of the routes
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env_hil import config as C  # noqa: E402
from env_hil.camera import _rgb, text_texture  # noqa: E402
from env_hil.scenario import Scenario  # noqa: E402

from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt  # noqa: E402


def _color(c):
    r = _rgb(c) / 255
    return Gf.Vec3f(*map(float, r))


def box(stage, path, x0, y0, x1, y1, z0, z1, color, collide=True):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    x = UsdGeom.Xformable(cube)
    x.AddTranslateOp().Set(Gf.Vec3d((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    x.AddScaleOp().Set(Gf.Vec3f(x1 - x0, y1 - y0, z1 - z0))
    cube.CreateDisplayColorAttr([color])
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def text_quad(stage, path, tex_path, center, normal, width, z0, z1):
    """Quad facing `normal` with the texture readable from that side."""
    n = np.array([normal[0], normal[1], 0.0])
    right = np.array([-normal[1], normal[0], 0.0])
    c = np.array([center[0], center[1], 0.0]) + 0.002 * n
    lb, rb = c - right * width / 2 + [0, 0, z0], c + right * width / 2 + [0, 0, z0]
    rt, lt = rb + [0, 0, z1 - z0], lb + [0, 0, z1 - z0]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in (lb, rb, rt, lt)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(*map(float, n))] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)]))

    mat = UsdShade.Material.Define(stage, path + "_mat")
    sh = UsdShade.Shader.Define(stage, path + "_mat/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    rd = UsdShade.Shader.Define(stage, path + "_mat/st")
    rd.CreateIdAttr("UsdPrimvarReader_float2")
    rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tx = UsdShade.Shader.Define(stage, path + "_mat/tex")
    tx.CreateIdAttr("UsdUVTexture")
    tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex_path)
    tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


def build(scn, out=None):
    out = Path(out or scn.usd)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "textures").mkdir(exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    fr = np.array(scn.free)
    box(stage, "/World/Floor", fr[:, 0].min() - .2, fr[:, 1].min() - .2, fr[:, 2].max() + .2, fr[:, 3].max() + .2,
        -0.05, 0.0, _color("#9A9CA0"))
    UsdGeom.Scope.Define(stage, "/World/Walls")
    for k, (x0, y0, x1, y1) in enumerate(scn.wall_boxes()):
        box(stage, f"/World/Walls/wall_{k:03d}", x0, y0, x1, y1, 0.0, scn.wall_h, _color("#C4C8D0"))

    UsdGeom.Scope.Define(stage, "/World/Objects")
    for o in scn.objects:
        x0, y0, x1, y1 = o.rect
        p = f"/World/Objects/{o.name}"
        box(stage, p, x0, y0, x1, y1, o.z[0], o.z[1], _color(o.color), collide=o.z[0] <= 0)
        if o.text:
            thin_x = (x1 - x0) < (y1 - y0)
            normals = [(1, 0), (-1, 0)] if thin_x else [(0, 1), (0, -1)]
            width = (y1 - y0) if thin_x else (x1 - x0)
            img = text_texture(o.text, o.color, width, o.z[1] - o.z[0])
            tex = out.parent / "textures" / f"{scn.key}_{o.name}.png"
            Image.fromarray(img).save(tex)
            for nx, ny in normals:
                cx = (x1 if nx > 0 else x0) if thin_x else (x0 + x1) / 2
                cy = (y0 + y1) / 2 if thin_x else (y1 if ny > 0 else y0)
                side = {(1, 0): "px", (-1, 0): "nx", (0, 1): "py", (0, -1): "ny"}[(nx, ny)]
                text_quad(stage, f"{p}_text_{side}", f"./textures/{tex.name}", (cx, cy), (nx, ny), width,
                          o.z[0], o.z[1])

    D = scn.env["D"]
    nodes = []
    for n in scn.decision_nodes():                   # boundary / trigger of every decision node
        g = sorted(n.goals)[0]
        route = scn.route_to(g)
        for m, sb, st in scn.boundaries(D, g):
            if m is n:
                nodes.append((n, route, sb, st))
    task = UsdGeom.Xform.Define(stage, "/World/Task")
    task.GetPrim().SetCustomData({
        "scenario": scn.key, "instruction": scn.instruction, "target": scn.target, "goals": scn.goals(),
        "corridor_width": scn.env["w"], "D_safe": D, "actions": ["LEFT", "RIGHT", "STRAIGHT", "STOP"],
        "decisions": [f"{n.id}: {'/'.join(scn.allowed(n))} (correct {scn.truth(n) if scn.target in n.goals else '-'})"
                      for n, *_ in nodes]})
    start = UsdGeom.Xform.Define(stage, "/World/Task/Start")
    start.AddTranslateOp().Set(Gf.Vec3d(float(scn.start[0]), float(scn.start[1]), 0.0))
    start.AddRotateZOp().Set(float(np.degrees(scn.start_heading)))
    UsdGeom.Scope.Define(stage, "/World/Task/Decisions")
    for i, (n, route, sb, st) in enumerate(nodes):
        for kind, s_, col in (("Boundary", sb, "#B91C1C"), ("Trigger", st, "#1D4ED8")):
            b0, b1 = scn.cross_segment(route.pos(s_)[0], route.heading(s_))
            d = b1 - b0
            cu = UsdGeom.Cube.Define(stage, f"/World/Task/Decisions/d{i}_{kind}")
            cu.CreateSizeAttr(1.0)
            x = UsdGeom.Xformable(cu)
            x.AddTranslateOp().Set(Gf.Vec3d(float((b0[0] + b1[0]) / 2), float((b0[1] + b1[1]) / 2), 0.01))
            x.AddRotateZOp().Set(float(np.degrees(np.arctan2(d[1], d[0]))))
            x.AddScaleOp().Set(Gf.Vec3f(float(np.hypot(*d)), 0.05, 0.02))
            cu.CreateDisplayColorAttr([_color(col)])
            cu.CreatePurposeAttr(UsdGeom.Tokens.guide)
            cu.GetPrim().SetCustomData({"node": n.id, "s": float(s_)})
    UsdGeom.Scope.Define(stage, "/World/Task/Routes")
    for g in scn.goals():
        r = scn.route_to(g)
        c = UsdGeom.BasisCurves.Define(stage, f"/World/Task/Routes/{Tf.MakeValidIdentifier('to_' + g)}")
        c.CreateTypeAttr(UsdGeom.Tokens.linear)
        c.CreatePointsAttr([Gf.Vec3f(float(px), float(py), 0.02) for px, py in r.pts])
        c.CreateCurveVertexCountsAttr([len(r.pts)])
        c.CreateWidthsAttr([0.05])
        c.CreateDisplayColorAttr([_color("#2F7A55" if g == scn.target else "#94A3B8")])
        c.CreatePurposeAttr(UsdGeom.Tokens.guide)
    stage.GetRootLayer().Save()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", default="t_junction")
    p.add_argument("--all", action="store_true")
    p.add_argument("--routes", default=None, metavar="GLOB", help="generated routes (env_hil/scenarios/routes)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="config overrides, e.g. corridor_width=3 D_safe=10 (geometry follows them)")
    a = p.parse_args()
    cfg = C.load(overrides=a.set)
    names = Scenario.available() if a.all else [a.scenario]
    if a.routes:
        from env_hil.gen_routes import ROUTES
        names = [str(f) for f in sorted(ROUTES.glob(a.routes + ("" if a.routes.endswith(".yaml") else ".yaml")))]
    for k in names:
        scn = Scenario.load(k, cfg)
        out = build(scn)
        print(f"{scn.name}: {out} ({len(scn.wall_boxes())} wall boxes, {len(scn.objects)} objects)")


if __name__ == "__main__":
    main()

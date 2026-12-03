"""Stand-in front camera: ray casting over the scenario's 2-D map (walls full height, objects with a
z-range, text drawn on their faces). Good enough for a VLM to read signs, door plates and aisle labels;
in Isaac Sim the frame comes from the USD scene instead.
"""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from env_hil.scenario import CELL

WALL = np.array([196, 200, 208], float)
CEIL = np.array([226, 228, 232], np.uint8)
FLOOR = np.array([150, 152, 156], np.uint8)


def _rgb(c):
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], float)


@lru_cache(maxsize=None)
def _font(px):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", px)
    except OSError:
        return ImageFont.load_default()


def _font_size(text, w_m, h_m, px_per_m=160):
    """Font size [px of the texture] of every line: one line per '\n', as large as the row height and the
    plate width (90 %) allow; the same size for all lines."""
    tw, th = max(16, int(w_m * px_per_m)), max(16, int(h_m * px_per_m))
    lines = text.split("\n")
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    size = int(0.75 * th / len(lines))
    while size > 6 and max(d.textlength(t, font=_font(size)) for t in lines) > 0.9 * tw:
        size -= 1
    return size, tw, th, lines


def text_height(text, w_m, h_m, px_per_m=160):
    """Cap height [m] of the text on a w_m x h_m plate (capital letters / digits ~0.72 of the font size)."""
    return 0.72 * _font_size(text, w_m, h_m, px_per_m)[0] / px_per_m


@lru_cache(maxsize=None)
def text_texture(text, color, w_m, h_m, px_per_m=160):
    """Text centred on a coloured plate of w_m x h_m metres (RGB array); '\n' starts a new row."""
    size, tw, th, lines = _font_size(text, w_m, h_m, px_per_m)
    im = Image.new("RGB", (tw, th), tuple(int(v) for v in _rgb(color)))
    d = ImageDraw.Draw(im)
    row = th / len(lines)
    for k, t in enumerate(lines):
        d.text((tw / 2, row * (k + 0.5)), t, fill="white", font=_font(size), anchor="mm")
    return np.asarray(im)


def _cast(scn, p, d, max_dist=60.0):
    """Walk the grid along ray p + t d; return the hits [(t, cell id, normal)] up to the first opaque one."""
    g, H = scn.grid, scn.wall_h
    ny, nx = g.shape
    fx, fy = (p[0] - scn.x0) / CELL, (p[1] - scn.y0) / CELL
    i, j = int(fx), int(fy)
    sx, sy = (1 if d[0] > 0 else -1), (1 if d[1] > 0 else -1)
    ddx = abs(CELL / d[0]) if d[0] else np.inf
    ddy = abs(CELL / d[1]) if d[1] else np.inf
    tx = ((i + 1 - fx) if sx > 0 else (fx - i)) * ddx
    ty = ((j + 1 - fy) if sy > 0 else (fy - j)) * ddy
    prev, hits = g[j, i], []
    while True:
        if tx < ty:
            t, i, n = tx, i + sx, (-sx, 0)
            tx += ddx
        else:
            t, j, n = ty, j + sy, (0, -sy)
            ty += ddy
        if t > max_dist or not (0 <= i < nx and 0 <= j < ny):
            return hits + [(t, 0, n)]
        cid = g[j, i]
        if cid != prev and cid != -1:
            hits.append((t, cid, n))
            if cid == 0:
                return hits
            o = scn.objects[cid - 1]
            if o.z[0] <= 0 and o.z[1] >= H:
                return hits
        prev = cid


def render(scn, pos, heading, w=448, h=336, fov_deg=90.0, cam_z=1.0):
    f = (w / 2) / np.tan(np.radians(fov_deg) / 2)
    img = np.empty((h, w, 3), np.uint8)
    img[: h // 2], img[h // 2:] = CEIL, FLOOR
    rows = np.arange(h)
    for col in range(w):
        off = np.arctan((w / 2 - col - 0.5) / f)           # left image columns look counter-clockwise
        a = heading + off
        d = np.array([np.cos(a), np.sin(a)])
        for t, cid, n in reversed(_cast(scn, pos, d)):     # far to near, so near objects overdraw
            dp = max(t * np.cos(off), 1e-3)
            if cid == 0:
                z0, z1, base, obj = 0.0, scn.wall_h, WALL, None
            else:
                obj = scn.objects[cid - 1]
                z0, z1, base = obj.z[0], obj.z[1], _rgb(obj.color)
            ytop, ybot = h / 2 - f * (z1 - cam_z) / dp, h / 2 - f * (z0 - cam_z) / dp
            r = rows[(rows >= max(ytop, 0)) & (rows < min(ybot, h))]
            if not len(r):
                continue
            shade = 0.82 if n[0] else 1.0
            if obj is not None and obj.text:
                x0, y0, x1, y1 = obj.rect
                face_w = (y1 - y0) if n[0] else (x1 - x0)
                tex = text_texture(obj.text, obj.color, face_w, z1 - z0)
                hit = np.asarray(pos) + t * d
                right = np.array([-n[1], n[0]])           # viewer's right on a face with normal n
                u = np.dot(hit - np.array([(x0 + x1) / 2, (y0 + y1) / 2]), right) / face_w + 0.5
                z = cam_z + (h / 2 - r) * dp / f
                v = (z1 - z) / (z1 - z0)
                tc = int(np.clip(u * tex.shape[1], 0, tex.shape[1] - 1))
                tr = np.clip((v * tex.shape[0]).astype(int), 0, tex.shape[0] - 1)
                img[r, col] = (tex[tr, tc] * shade).astype(np.uint8)
            else:
                img[r, col] = (base * shade).astype(np.uint8)
    return img

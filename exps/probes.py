"""Synthetic perception probes with known answers for the three tasks (Phase 4.1 / 4.2: accuracy vs image
resolution, object size, distractors and number of frames). Rendered at BASE = 1344x1008 (4:3) and resized by
the caller to the tested resolution, as a camera image would be downscaled before the VLM.

Each probe varies the quantities the task models use (methods.tasks): the object's size in pixels (distance),
the number of similar objects k, and, for the history probes, how many frames are needed.

Single-frame families (one image):
    vln     instruction grounding (T1): find the "<colour> <shape>" sign among k+1 signs (distractors share
            its colour or shape); answer left / middle / right of the image. scale = sign height.
    insp    reading anomaly (T2): k digital temperature displays; answer whether any reads above 80 (yes / no,
            balanced). scale = digit height.
    follow  target re-identification (T3): k+1 persons, each with a shirt and a hat colour; the target is given by
            both, and every distractor shares one of them with it; answer left / middle / right. scale = height.
History families (n frames, oldest first; one frame alone gives no answer, occlusions make more frames robust):
    motion  (T3) the target walks left or right among standing distractors.
    approach (T1) the robot drives toward or away from the target sign (sign grows / shrinks).

make(family, scale, k, seed, n_frames) -> Probe(frames: list[np.ndarray], question, answer, options)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

BASE = (1344, 1008)
COLOURS = {"red": (210, 40, 40), "green": (40, 160, 60), "blue": (40, 80, 210), "yellow": (230, 200, 40),
           "purple": (140, 60, 170), "orange": (240, 130, 30), "white": (245, 245, 245), "black": (25, 25, 25)}
SHAPES = ("circle", "triangle", "square")
SCALES = {"vln": (40, 80, 160), "insp": (16, 32, 64), "follow": (80, 160, 320),
          "motion": (160,), "approach": (100,)}        # object size in BASE pixels (small / medium / large)
KS = {"vln": (1, 2), "insp": (1, 2, 4), "follow": (1, 2), "motion": (2,), "approach": (1,)}
FAMILIES_SINGLE = ("vln", "insp", "follow")
FAMILIES_HISTORY = ("motion", "approach")
SLOTS3 = ("left", "middle", "right")


@dataclass
class Probe:
    family: str
    scale: int
    k: int
    seed: int
    frames: list = field(repr=False)
    question: str = ""
    answer: str = ""
    options: tuple = ()


def _background(rng) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """Indoor scene: wall, floor in perspective, some clutter texture."""
    W, H = BASE
    im = Image.new("RGB", BASE, tuple(int(v) for v in rng.integers(150, 200, 3)))
    d = ImageDraw.Draw(im)
    hz = int(H * rng.uniform(0.42, 0.5))
    d.polygon([(0, H), (W, H), (int(W * 0.62), hz), (int(W * 0.38), hz)], fill=tuple(int(v) for v in rng.integers(95, 135, 3)))
    for _ in range(int(rng.integers(6, 14))):          # wall / floor clutter (posters, boxes) in muted colours
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        w, h = int(rng.integers(20, 120)), int(rng.integers(20, 120))
        c = tuple(int(v) for v in rng.integers(90, 190, 3))
        d.rectangle([x, y, x + w, y + h], fill=c)
    noise = rng.integers(-12, 12, (H, W, 3))
    return Image.fromarray(np.clip(np.asarray(im).astype(int) + noise, 0, 255).astype(np.uint8)), None


def _sign(d, cx, cy, s, colour, shape):
    """Sign of height s: white board with a coloured symbol."""
    d.rectangle([cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2], fill=(240, 240, 240), outline=(30, 30, 30),
                width=max(1, s // 30))
    r = int(s * 0.35)
    c = COLOURS[colour]
    if shape == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c)
    elif shape == "square":
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=c)
    else:
        d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=c)
    d.line([cx, cy + s // 2, cx, cy + s], fill=(60, 60, 60), width=max(1, s // 25))   # post


def _person(d, cx, foot, h, shirt, hat):
    """Person of height h standing at (cx, foot): legs, shirt, head, hat."""
    w = int(h * 0.28)
    d.rectangle([cx - w // 3, foot - int(h * 0.45), cx + w // 3, foot], fill=(50, 50, 70))            # legs
    d.rectangle([cx - w // 2, foot - int(h * 0.8), cx + w // 2, foot - int(h * 0.45)], fill=COLOURS[shirt])
    r = int(h * 0.09)
    hy = foot - int(h * 0.8) - r
    d.ellipse([cx - r, hy - r, cx + r, hy + r], fill=(225, 190, 160))                               # head
    d.rectangle([cx - int(r * 1.3), hy - int(r * 1.6), cx + int(r * 1.3), hy - int(r * 0.6)], fill=COLOURS[hat])


def _gauge(d, cx, cy, r, needle_deg):
    """Dial gauge: 240 deg scale from 150 deg (min) clockwise to 30 deg (max); green 150..-30 (first 180 deg of
    the scale), red the last 60 deg. needle_deg: angle on the scale, 0..240."""
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(250, 250, 250), outline=(20, 20, 20), width=max(1, r // 12))
    box = [cx - int(r * 0.8), cy - int(r * 0.8), cx + int(r * 0.8), cy + int(r * 0.8)]
    wa = max(2, r // 6)
    # PIL angles: 0 = 3 o'clock, clockwise. Scale start 150 deg (8 o'clock), +240 deg clockwise.
    d.arc(box, 150, 150 + 180, fill=COLOURS["green"], width=wa)
    d.arc(box, 150 + 180, 150 + 240, fill=COLOURS["red"], width=wa)
    a = np.deg2rad(150 + needle_deg)
    d.line([cx, cy, cx + int(r * 0.75 * np.cos(a)), cy + int(r * 0.75 * np.sin(a))], fill=(10, 10, 10),
           width=max(1, r // 10))
    d.ellipse([cx - r // 8, cy - r // 8, cx + r // 8, cy + r // 8], fill=(10, 10, 10))


def _arr(im):
    return np.ascontiguousarray(np.asarray(im.convert("RGB")))


def _vln(scale, k, rng, seed):
    im, _ = _background(rng)
    d = ImageDraw.Draw(im)
    W, H = BASE
    cols = list(rng.permutation(["red", "green", "blue", "yellow", "purple", "orange"]))
    target = (cols[0], SHAPES[int(rng.integers(3))])
    # distractors share colour or shape with the target
    objs = [target]
    while len(objs) < k + 1:
        o = (target[0], SHAPES[int(rng.integers(3))]) if rng.random() < 0.5 else (cols[len(objs)], target[1])
        if o not in objs:
            objs.append(o)
    slots = list(rng.permutation(3))[:k + 1]
    xs = (int(W * 0.18), int(W * 0.5), int(W * 0.82))
    for (c, s), sl in zip(objs, slots):
        _sign(d, xs[sl] + int(rng.integers(-W // 20, W // 20)), int(H * rng.uniform(0.3, 0.45)), scale, c, s)
    # (positional wording: "left / ahead / right" made Qwen2.5-VL-3B answer "left" regardless of the image)
    q = (f"Find the sign with the {target[0]} {target[1]}. Is that sign on the left, in the middle, or on the right "
         f"of the image? Answer with one word: left, middle or right.")
    return [_arr(im)], q, SLOTS3[slots[0]], SLOTS3


def _font(size):
    from PIL import ImageFont
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _insp(scale, k, rng, seed):
    """k digital temperature displays on a panel; anomaly: one reads above 80. scale = digit height.
    (A dial-gauge version, 'needle in the red zone', was answered 'no' by Qwen2.5-VL-3B at every size.)"""
    im, _ = _background(rng)
    d = ImageDraw.Draw(im)
    W, H = BASE
    anomaly = bool(seed % 2)                             # balanced yes / no
    bad = int(rng.integers(k)) if anomaly else -1
    fnt = _font(scale)
    dw, dh = int(scale * 2.2), int(scale * 1.5)          # display box (two digits)
    gap = int(scale * 0.8)
    pw = k * dw + (k + 1) * gap
    x0, y0 = int(W / 2 - pw / 2), int(H * rng.uniform(0.25, 0.4))
    d.rectangle([x0, y0, x0 + pw, y0 + dh + 2 * gap], fill=(120, 130, 140))
    for i in range(k):
        v = int(rng.integers(85, 100)) if i == bad else int(rng.integers(20, 76))
        bx = x0 + gap + i * (dw + gap)
        d.rectangle([bx, y0 + gap, bx + dw, y0 + gap + dh], fill=(20, 25, 20))
        d.text((bx + dw // 2, y0 + gap + dh // 2), f"{v}", fill=(90, 240, 90), font=fnt, anchor="mm")
    q = ("Each display on this equipment panel shows a temperature. Is any temperature above 80? "
         "Answer with one word: yes or no.")
    return [_arr(im)], q, ("yes" if anomaly else "no"), ("yes", "no")


def _a(word):
    return ("an " if word[0] in "aeiou" else "a ") + word


def _people(rng, k):
    shirts = list(rng.permutation(["red", "green", "blue", "yellow", "purple", "orange"]))
    hats = list(rng.permutation(["white", "black", "yellow", "red", "blue", "green"]))
    target = (shirts[0], hats[0])
    objs = [target]
    i = 1
    while len(objs) < k + 1:
        o = (target[0], hats[i]) if len(objs) % 2 else (shirts[i], target[1])
        if o not in objs and o[0] != o[1]:
            objs.append(o)
        i += 1
    return target, objs


def _follow(scale, k, rng, seed):
    im, _ = _background(rng)
    d = ImageDraw.Draw(im)
    W, H = BASE
    target, objs = _people(rng, k)
    slots = list(rng.permutation(3))[:k + 1]
    xs = (int(W * 0.2), int(W * 0.5), int(W * 0.8))
    foot = int(H * rng.uniform(0.7, 0.85))
    for (s, h), sl in zip(objs, slots):
        _person(d, xs[sl] + int(rng.integers(-W // 25, W // 25)), foot, scale, s, h)
    q = (f"Find the person wearing {_a(target[0])} shirt and {_a(target[1])} hat. Is that person on the left, in the "
         f"middle, or on the right of the image? Answer with one word: left, middle or right.")
    return [_arr(im)], q, SLOTS3[slots[0]], SLOTS3


def _occlude(d, box, rng):
    d.rectangle(box, fill=tuple(int(v) for v in rng.integers(100, 140, 3)))


def _motion(scale, k, rng, seed, n):
    W, H = BASE
    target, objs = _people(rng, k)
    right = bool(seed % 2)
    x_start, x_end = (0.2, 0.8) if right else (0.8, 0.2)
    xs_d = [int(W * v) for v in rng.uniform(0.15, 0.85, k)]
    foot = int(H * 0.8)
    bg_seed = int(rng.integers(1 << 30))
    t = np.linspace(0, 1, 4)[-n:] if n > 1 else np.array([rng.uniform(0, 1)])   # the last n of 4 frames
    frames = []
    for i, ti in enumerate(t):
        im, _ = _background(np.random.default_rng(bg_seed))
        d = ImageDraw.Draw(im)
        for (s, h), xd in zip(objs[1:], xs_d):
            _person(d, xd, foot, scale, s, h)
        xt = int(W * (x_start + (x_end - x_start) * ti))
        _person(d, xt, foot, scale, *target)
        if rng.random() < 0.3:                           # target occluded in this frame
            _occlude(d, [xt - scale // 3, foot - scale, xt + scale // 3, foot], rng)
        frames.append(_arr(im))
    q = (f"The images are consecutive camera frames, oldest first. Is the person wearing {_a(target[0])} shirt and "
         f"{_a(target[1])} hat walking to the left or to the right? Answer with one word: left or right.")
    return frames, q, ("right" if right else "left"), ("left", "right")


def _approach(scale, k, rng, seed, n):
    W, H = BASE
    closer = bool(seed % 2)
    col, shp = str(rng.choice(["red", "green", "blue", "yellow"])), SHAPES[int(rng.integers(3))]
    s0, s1 = (0.6, 1.6) if closer else (1.6, 0.6)
    cx = int(W * rng.uniform(0.35, 0.65))
    bg_seed = int(rng.integers(1 << 30))
    t = np.linspace(0, 1, 4)[-n:] if n > 1 else np.array([rng.uniform(0, 1)])
    frames = []
    for ti in t:
        im, _ = _background(np.random.default_rng(bg_seed))
        d = ImageDraw.Draw(im)
        s = int(scale * (s0 + (s1 - s0) * ti))
        _sign(d, cx, int(H * 0.4), s, col, shp)
        if rng.random() < 0.3:
            _occlude(d, [cx - s, int(H * 0.4) - s, cx + s, int(H * 0.4) + s], rng)
        frames.append(_arr(im))
    q = (f"The images are consecutive camera frames from a moving robot, oldest first. Is the robot getting closer "
         f"to the sign with the {col} {shp} or moving away from it? Answer with one word: closer or away.")
    return frames, q, ("closer" if closer else "away"), ("closer", "away")


def make(family: str, scale: int, k: int, seed: int, n_frames: int = 1) -> Probe:
    rng = np.random.default_rng([(FAMILIES_SINGLE + FAMILIES_HISTORY).index(family), scale, k, seed])
    if family in FAMILIES_SINGLE:
        frames, q, a, o = {"vln": _vln, "insp": _insp, "follow": _follow}[family](scale, k, rng, seed)
    else:
        frames, q, a, o = {"motion": _motion, "approach": _approach}[family](scale, k, rng, seed, n_frames)
    return Probe(family, scale, k, seed, frames, q, a, o)


def parse(text: str, options) -> str | None:
    """First option word in the answer (case-insensitive); None if none."""
    t = text.lower()
    hits = [(t.find(o), o) for o in options if o in t]
    return min(hits)[1] if hits else None


if __name__ == "__main__":       # write examples for a visual check
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    for fam in FAMILIES_SINGLE:
        for sc in SCALES[fam]:
            p = make(fam, sc, max(KS[fam]), 1)
            Image.fromarray(p.frames[0]).resize((672, 504)).save(f"{out}/{fam}_{sc}.png")
            print(fam, sc, p.answer, "|", p.question)
    for fam in FAMILIES_HISTORY:
        p = make(fam, SCALES[fam][0], KS[fam][0], 1, 4)
        Image.fromarray(np.concatenate([np.asarray(Image.fromarray(f).resize((336, 252))) for f in p.frames], 1)
                        ).save(f"{out}/{fam}.png")
        print(fam, p.answer, "|", p.question)

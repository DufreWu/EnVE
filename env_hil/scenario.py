"""Parameterised scenario: one YAML file per scene (env_hil/scenarios/*.yaml), one program for all.

A scenario only differs in its map (-> USD scene), its decision boundaries, its target signs and its task
instruction. Numbers in the map / route may be expressions of
    w   corridor width   (config corridor_width)
    D   safe decision distance D_safe (config), so the approach is long enough for any D
    and the scenario's own `params` (evaluated in order, may use w, D and earlier params).

YAML keys:
    name, order, description, usd    display name, position in listings, one line, USD file (rel. to env_hil/)
    wall_h                           wall height [m] (default 2.6)
    params: {name: expr}             scenario constants
    free: [[x0, y0, x1, y1], ...]    free-space rectangles [m]; everything else is wall
    objects: [{name, rect, z: [z0, z1], color, text?}]   boxes / signs / door plates / aisle labels
    start: [x, y]                    robot start (at rest), heading along the first route segment
    route:                           decision tree; every node:
        path: [[x, y], ...]            waypoints from the end of the parent's path (root: from start)
        goal: name                     leaf: the robot stops at the end of the path
        actions: {LEFT|RIGHT|STRAIGHT: node}   decision at the end of the path (STOP is always allowed)
        boundary: expr                 decision boundary this far before the end of the path (default 1.0)
        hint: text                     situation description for the VLM question
        v_max: expr                    speed limit along this node's path (narrow aisles)
        D_safe: expr                   this decision's safe decision distance (default: config D_safe)
        workload: {res, n_img, n_txt}  this decision's VLM input (default: config camera.res / n_img, vlm.n_txt)
    target: goal name
    instruction                      the task; the question is config vlm.question unless `question` is set
"""
import ast
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
SCENARIOS = HERE / "scenarios"
CELL = 0.1          # map grid [m]
STOP = "STOP"

ACTIONS = ["LEFT", "STRAIGHT", "RIGHT", STOP]           # prompt order of the options

# ----- answer protocols ---------------------------------------------------------------------------------
# How the VLM answers a decision: the question form, how the action is read from the output, and when the
# answer is final (generation stops there: later tokens cannot change the action, so the robot can act).
#   direct   one word; the first offered action named in the output
#   reason   the sign row that leads to the destination, then "Action: X" (grounding before deciding)
#   cot      one or two free sentences, then "Action: X"
#   json     structured output {"row": ..., "arrow": ..., "action": ...}; row / arrow are scored separately
#            (exps/vlm_pareto.py: extraction accuracy)
PROTOCOLS = {
    "direct": None,          # the scenario's / config's vlm.question
    "reason": ("Look at the direction sign. First copy the row of the sign that leads to your destination, then "
               "choose the action from: {actions}. Reply exactly in the form: Row: <sign row>. Action: <action>. "
               "If no row leads to your destination, reply: Row: none. Action: STOP"),
    "cot": ("Think step by step in one or two short sentences: which row of the sign leads to your destination, "
            "and which way does its arrow point? Then end with: Action: <one of {actions}>"),
    "json": ('Read the direction sign. Reply with one JSON object and nothing else: {"row": "<the sign row that '
             'leads to your destination, or none>", "arrow": "<left, right, up or none>", "action": "<one of '
             '{actions}>"}'),
}
_ACTION_RE = re.compile(r"action\W*\s*(LEFT|RIGHT|STRAIGHT|STOP|UP|FORWARD|AHEAD)\b", re.I)
_JSON_ACTION_RE = re.compile(r'"action"\s*:\s*"\s*(LEFT|RIGHT|STRAIGHT|STOP|UP|FORWARD|AHEAD)\b', re.I)
_SYN = {"UP": "STRAIGHT", "FORWARD": "STRAIGHT", "AHEAD": "STRAIGHT"}     # the sign's up arrow = straight on
_WORD_RE = re.compile(r"\b(LEFT|RIGHT|STRAIGHT|STOP)\b", re.I)


def protocol_form(protocol):
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown answer protocol {protocol!r}; have {', '.join(PROTOCOLS)}")
    return PROTOCOLS[protocol]


def action_done(text, protocol):
    """True once the output contains its final action (stop condition of the generation)."""
    if protocol == "direct":
        return bool(_WORD_RE.search(text))
    if protocol == "json":
        return bool(_JSON_ACTION_RE.search(text))
    protocol_form(protocol)
    return bool(_ACTION_RE.search(text))


def parse_answer(text, options, protocol="direct"):
    """{action, valid, row, arrow} of a VLM output. action: the protocol's final action if it is one of
    `options`, else None. valid: the output has the protocol's form (direct: an action word; reason / cot:
    "Action: X"; json: a parseable object with an action). row / arrow: json only."""
    import json

    out = dict(action=None, valid=False, row=None, arrow=None)
    if protocol == "direct":
        hits = [(m.start(), m.group(1).upper()) for m in _WORD_RE.finditer(text) if m.group(1).upper() in options]
        out["valid"] = bool(_WORD_RE.search(text))
        out["action"] = min(hits)[1] if hits else None
        return out
    if protocol == "json":
        i, obj = text.find("{"), None
        if i >= 0:
            j = text.find("}", i)
            try:
                obj = json.loads(text[i:j + 1]) if j > i else None
            except ValueError:
                obj = None
        if isinstance(obj, dict):
            out["row"] = str(obj.get("row", "")).strip() or None
            out["arrow"] = str(obj.get("arrow", "")).strip().lower() or None
            a = str(obj.get("action", "")).strip().upper()
            a = _SYN.get(a, a)
            out["valid"] = a in ACTIONS
        else:                    # stopped at the action (object not closed) or malformed: the fields one by one
            m = _JSON_ACTION_RE.search(text)
            a = _SYN.get(m.group(1).upper(), m.group(1).upper()) if m else ""
            for k in ("row", "arrow"):
                f = re.search(rf'"{k}"\s*:\s*"([^"]*)"', text)
                out[k] = (f.group(1).strip() or None) if f else None
            if out["arrow"]:
                out["arrow"] = out["arrow"].lower()
            out["valid"] = bool(m) and text.lstrip().startswith(("{", "```"))
        out["action"] = a if a in options else None
        return out
    protocol_form(protocol)
    m = _ACTION_RE.search(text)
    if m:
        a = _SYN.get(m.group(1).upper(), m.group(1).upper())
        out["valid"], out["action"] = True, (a if a in options else None)
    return out


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def _expr(x, env):
    """Number or arithmetic expression over the names in env."""
    if isinstance(x, (int, float)):
        return float(x)

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id in env:
            return float(env[n.id])
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError(f"bad expression {x!r} (names: {sorted(env)})")
    return ev(ast.parse(str(x), mode="eval").body)


def _pts(v, env):
    return [[_expr(a, env) for a in p] for p in v]


class Polyline:
    def __init__(self, pts):
        self.pts = np.asarray(pts, float)
        seg = np.diff(self.pts, axis=0)
        self.seg_len = np.hypot(*seg.T)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.cum[-1])

    def extend(self, pts):
        return Polyline(np.vstack([self.pts, np.asarray(pts, float)]))

    def _seg(self, s):
        return int(np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.seg_len) - 1))

    def pos(self, s):
        s = np.atleast_1d(np.asarray(s, float))
        i = np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.seg_len) - 1)
        L = self.seg_len[i]
        w = np.clip(np.divide(s - self.cum[i], L, out=np.zeros_like(s), where=L > 0), 0.0, 1.0)
        return self.pts[i] + w[:, None] * (self.pts[i + 1] - self.pts[i])

    def heading(self, s):
        i = self._seg(s)
        d = self.pts[i + 1] - self.pts[i]
        return float(np.arctan2(d[1], d[0]))

    def corners(self, min_deg=30):
        """(arc length, turn angle [rad]) of the inner vertices that turn more than min_deg."""
        out = []
        for i in range(1, len(self.pts) - 1):
            a, b = self.pts[i] - self.pts[i - 1], self.pts[i + 1] - self.pts[i]
            ang = abs(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))
            if ang > np.radians(min_deg):
                out.append((float(self.cum[i]), float(ang)))
        return out

    def project(self, p, s_hint, window=1.5):
        """Arc length of the closest point to p, searched within s_hint +- window."""
        ss = np.linspace(max(0.0, s_hint - window), min(self.length, s_hint + window), 61)
        d = np.hypot(*(self.pos(ss) - p).T)
        return float(ss[int(d.argmin())])


@dataclass
class Obj:
    name: str
    rect: tuple
    z: tuple
    color: str
    text: str = ""


@dataclass
class Node:
    id: str
    path: list                       # waypoints after the parent's end
    boundary: float = 1.0
    hint: str = ""
    v_max: float = np.inf
    goal: str | None = None
    actions: dict = field(default_factory=dict)
    goals: set = field(default_factory=set)      # goals reachable from here
    D_safe: float | None = None                  # per-decision safe distance (None: config D_safe)
    workload: dict | None = None                 # per-decision VLM input {res, n_img, n_txt}

    @property
    def is_leaf(self):
        return not self.actions


class Scenario:
    def __init__(self, cfg, path=None, w=2.0, D=5.0, global_cfg=None):
        self.cfg, self.path = cfg, path
        self.name = cfg["name"]
        self.key = Path(path).stem if path else re.sub(r"\W+", "_", self.name.lower())
        self.description = cfg.get("description", "")
        self.usd = HERE / cfg.get("usd", f"scenes/{self.key}.usda")
        self.env = {"w": float(w), "D": float(D)}
        for k, v in (cfg.get("params") or {}).items():
            self.env[k] = _expr(v, self.env)
        e = self.env
        self.wall_h = _expr(cfg.get("wall_h", 2.6), e)
        self.free = [tuple(_expr(a, e) for a in r) for r in cfg["free"]]
        self.objects = [Obj(o["name"], tuple(_expr(a, e) for a in o["rect"]),
                            tuple(_expr(a, e) for a in o.get("z", [0, 1])), o.get("color", "#9AA3AF"),
                            str(o.get("text", ""))) for o in cfg.get("objects", [])]
        self.start = np.array([_expr(a, e) for a in cfg["start"]])
        self.root = self._node(cfg["route"], "root")
        self.target = str(cfg["target"])
        if self.target not in self.root.goals:
            raise ValueError(f"{self.name}: target {self.target!r} not among goals {sorted(self.root.goals)}")
        self.instruction = cfg["instruction"]
        self.option_order = cfg.get("option_order")     # "node": options in node.actions order (own shuffle)
        g = global_cfg or {}
        self._question = cfg.get("question", g.get("vlm", {}).get("question",
                                 "{instruction} {hint} Choose the next navigation action: {actions}."))
        self.start_heading = Polyline([self.start] + self.root.path).heading(0.0)
        self._build_grid()

    def _node(self, c, nid):
        n = Node(nid, _pts(c.get("path", []), self.env), _expr(c.get("boundary", 1.0), self.env),
                 c.get("hint", ""), _expr(c.get("v_max", np.inf), self.env), c.get("goal"),
                 D_safe=_expr(c["D_safe"], self.env) if "D_safe" in c else None,
                 workload={k: int(v) for k, v in c["workload"].items()} if c.get("workload") else None)
        for a, sub in (c.get("actions") or {}).items():
            a = str(a).upper()
            if a not in ("LEFT", "RIGHT", "STRAIGHT"):
                raise ValueError(f"{self.name}: action {a!r} at {nid}; use LEFT / RIGHT / STRAIGHT")
            n.actions[a] = self._node(sub, f"{nid}/{a}")
        if n.is_leaf:
            if n.goal is None:
                raise ValueError(f"{self.name}: leaf {nid} needs a goal")
            n.goals = {str(n.goal)}
        else:
            n.goals = set().union(*(s.goals for s in n.actions.values()))
        return n

    # ----- loading ---------------------------------------------------------------------------
    @classmethod
    def load(cls, name, cfg=None):
        """Scenario by name (env_hil/scenarios/<name>.yaml) or path, sized by the env config."""
        p = Path(name)
        if not p.suffix:
            p = SCENARIOS / f"{name}.yaml"
        with open(p) as f:
            c = yaml.safe_load(f)
        g = cfg or {}
        return cls(c, p, w=g.get("corridor_width", 2.0), D=g.get("D_safe", 5.0), global_cfg=g)

    def D_of(self, node, D_safe):
        """Safe decision distance of a node: its own D_safe, else the config one."""
        return node.D_safe if node.D_safe is not None else D_safe

    def workload_of(self, node, cfg):
        """VLM input of a node: (res, n_img, n_txt), its own or the config's."""
        w = node.workload or {}
        return (int(w.get("res", cfg["camera"]["res"])), int(w.get("n_img", cfg["camera"]["n_img"])),
                int(w.get("n_txt", cfg["vlm"]["n_txt"])))

    def segments(self, D_safe, goal=None):
        """{node id: D_i}: route length from each decision's trigger to the next one's (last: to the goal)."""
        b = self.boundaries(D_safe, goal)
        end = self.route_to(goal).length
        return {n.id: (b[i + 1][2] if i + 1 < len(b) else end) - st for i, (n, _, st) in enumerate(b)}

    @staticmethod
    def available():
        """Scenario names, by their `order` key (then name)."""
        def key(p):
            with open(p) as f:
                return yaml.safe_load(f).get("order", 99), p.stem
        return [p.stem for p in sorted(SCENARIOS.glob("*.yaml"), key=key)]

    # ----- task --------------------------------------------------------------------------------
    def allowed(self, node):
        return list(node.actions) + [STOP]

    def truth(self, node):
        """Correct action at a decision node (towards the target goal); None off the route (after a wrong
        branch, no action leads to the target)."""
        return next((a for a, s in node.actions.items() if self.target in s.goals), None)

    def options(self, node, exclude=()):
        """Allowed actions in a fixed order for the prompt, without `exclude` (branches already tried).
        node.actions lists the correct branch last (route generator), so listing them in that order would put
        the answer at a fixed position (just before STOP)."""
        acts = [a for a in self.allowed(node) if a not in exclude]
        return acts if self.option_order == "node" else sorted(acts, key=ACTIONS.index)

    def question(self, node, protocol="direct", exclude=()):
        """The VLM question at a decision node for an answer protocol (PROTOCOLS). direct uses the scenario's /
        config's question template; the others the instruction + hint + the protocol's answer form."""
        acts = ", ".join(self.options(node, exclude))
        hint = node.hint
        if exclude:                  # recovery: before the answer form, so the form stays the last instruction
            hint += (f" You already drove into the {' and the '.join(sorted(exclude))} branch here; "
                     f"{'they are dead ends' if len(exclude) > 1 else 'it is a dead end'}, so choose another way.")
        if protocol == "direct":
            q = self._question.format(instruction=self.instruction, hint=hint, actions=acts)
        else:
            q = f"{self.instruction} {hint} " + protocol_form(protocol).replace("{actions}", acts)
        return q.replace("  ", " ")

    def parse(self, text, node, protocol="direct", exclude=()):
        """Navigation action of a VLM output under `protocol`, restricted to the offered options, or None."""
        return parse_answer(text, self.options(node, exclude), protocol)["action"]

    def parse_full(self, text, node, protocol="direct", exclude=()):
        """parse_answer for this node: {action, valid, row, arrow}."""
        return parse_answer(text, self.options(node, exclude), protocol)

    def decision_nodes(self, node=None):
        node = node or self.root
        out = [] if node.is_leaf else [node]
        for s in node.actions.values():
            out += self.decision_nodes(s)
        return out

    def chain(self, goal=None):
        """Nodes from the root to `goal` (default: the target)."""
        goal, n, out = goal or self.target, self.root, [self.root]
        while not n.is_leaf:
            n = next(s for s in n.actions.values() if goal in s.goals)
            out.append(n)
        return out

    def route_to(self, goal=None):
        pts = [self.start]
        for n in self.chain(goal):
            pts += n.path
        return Polyline(pts)

    def goals(self):
        return sorted(self.root.goals)

    def boundaries(self, D_safe, goal=None):
        """Along the route to `goal`: [(node, s_boundary, s_trigger)] for each decision node."""
        out, pts = [], [self.start]
        for n in self.chain(goal):
            pts += n.path
            if not n.is_leaf:
                L = Polyline(pts).length
                out.append((n, L - n.boundary, L - n.boundary - self.D_of(n, D_safe)))
        return out

    # ----- geometry ----------------------------------------------------------------------------
    def _build_grid(self):
        """Grid of cell ids: -1 free, 0 wall, k > 0 objects[k-1] (on top of free space)."""
        r = np.array(self.free + [o.rect for o in self.objects])
        self.x0, self.y0 = r[:, 0].min() - 1, r[:, 1].min() - 1
        nx = int(round((r[:, 2].max() + 1 - self.x0) / CELL))
        ny = int(round((r[:, 3].max() + 1 - self.y0) / CELL))
        g = np.zeros((ny, nx), np.int32)

        def idx(rect):
            x0, y0, x1, y1 = rect
            return (slice(int(round((y0 - self.y0) / CELL)), int(round((y1 - self.y0) / CELL))),
                    slice(int(round((x0 - self.x0) / CELL)), int(round((x1 - self.x0) / CELL))))

        for rect in self.free:
            g[idx(rect)] = -1
        for k, o in enumerate(self.objects, 1):
            g[idx(o.rect)] = k
        self.grid = g

    def wall_boxes(self, thick=2):
        """Wall as rectangles [x0, y0, x1, y1]: the wall cells within `thick` cells of free space,
        merged into as few rectangles as possible (rows -> runs -> stacked runs). For USD."""
        w = self.grid == 0
        near = np.zeros_like(w)
        nonwall = ~w
        for dj in range(-thick, thick + 1):
            for di in range(-thick, thick + 1):
                near |= np.roll(np.roll(nonwall, dj, 0), di, 1)
        m = w & near
        runs = {}
        for j, row in enumerate(m):
            i = 0
            while i < len(row):
                if row[i]:
                    k = i
                    while k < len(row) and row[k]:
                        k += 1
                    runs.setdefault((i, k), []).append(j)
                    i = k
                else:
                    i += 1
        out = []
        for (i0, i1), js in runs.items():
            start = prev = js[0]
            for j in js[1:] + [None]:
                if j is not None and j == prev + 1:
                    prev = j
                    continue
                out.append((self.x0 + i0 * CELL, self.y0 + start * CELL, self.x0 + i1 * CELL, self.y0 + (prev + 1) * CELL))
                if j is not None:
                    start = prev = j
        return out

    def walls(self):
        """Wall segments between wall and non-wall cells: list of (p0, p1, outward normal into the wall)."""
        w = self.grid == 0
        out = []
        for axis in (0, 1):                       # 0: edges between columns (vertical), 1: between rows
            d = w[:, 1:] != w[:, :-1] if axis == 0 else w[1:, :] != w[:-1, :]
            into = w[:, 1:] if axis == 0 else w[1:, :]          # wall on the + side?
            lines = d.T if axis == 0 else d
            sides = into.T if axis == 0 else into
            for i, (line, side) in enumerate(zip(lines, sides)):
                j = 0
                while j < len(line):
                    if not line[j]:
                        j += 1
                        continue
                    k, sg = j, side[j]
                    while k < len(line) and line[k] and side[k] == sg:
                        k += 1
                    c = (i + 1) * CELL
                    if axis == 0:
                        p0, p1 = (self.x0 + c, self.y0 + j * CELL), (self.x0 + c, self.y0 + k * CELL)
                        n = (1.0, 0.0) if sg else (-1.0, 0.0)
                    else:
                        p0, p1 = (self.x0 + j * CELL, self.y0 + c), (self.x0 + k * CELL, self.y0 + c)
                        n = (0.0, 1.0) if sg else (0.0, -1.0)
                    out.append((p0, p1, n))
                    j = k
        return out

    def cross_segment(self, p, heading):
        """Segment through p perpendicular to heading, from wall to wall (decision boundary lines)."""
        p = np.asarray(p, float)
        n = np.array([-np.sin(heading), np.cos(heading)])

        def reach(sign):
            d = 0.0
            while d < 50:
                q = p + sign * (d + CELL / 2) * n
                i, j = int((q[0] - self.x0) / CELL), int((q[1] - self.y0) / CELL)
                if self.grid[j, i] == 0:
                    return d
                d += CELL / 2
            return d

        return p - reach(-1) * n, p + reach(1) * n

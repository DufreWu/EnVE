"""Environment config (env_hil/config.yaml) with dotted command-line overrides and sweeps."""
import copy
import itertools
from pathlib import Path

import numpy as np
import yaml

DEFAULT = Path(__file__).resolve().parent / "config.yaml"


def load(path=DEFAULT, overrides=()):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for kv in overrides:
        k, v = kv.split("=", 1)
        set_key(cfg, k, yaml.safe_load(v))
    return cfg


def get_key(cfg, key):
    for p in key.split("."):
        cfg = cfg[p]
    return cfg


def set_key(cfg, key, value):
    *head, last = key.split(".")
    d = cfg
    for p in head:
        d = d[p]
    if last not in d:
        raise KeyError(f"unknown config key {key!r}")
    d[last] = value


def _values(cfg, spec):
    """'key=1,2,3' | 'key=a:b:step' | 'key' (use sweep_defaults) -> (key, [values])."""
    if "=" not in spec:
        return spec, list(cfg["sweep_defaults"][spec])
    k, v = spec.split("=", 1)
    if ":" in v:
        a, b, s = (float(x) for x in v.split(":"))
        return k, [float(x) for x in np.round(np.arange(a, b + 1e-9, s), 6)]
    return k, [yaml.safe_load(x) for x in v.split(",")]


def grid(cfg, sweeps):
    """All configs of the sweep grid: [(dict of swept values, cfg copy)]."""
    axes = [_values(cfg, s) for s in sweeps]
    out = []
    for combo in itertools.product(*[vals for _, vals in axes]):
        c = copy.deepcopy(cfg)
        point = {}
        for (k, _), v in zip(axes, combo):
            get_key(c, k)                     # validates the key
            set_key(c, k, v)
            point[k] = v
        out.append((point, c))
    return out


def image_size(cfg):
    w = int(cfg["camera"]["res"])
    return w, w * 3 // 4

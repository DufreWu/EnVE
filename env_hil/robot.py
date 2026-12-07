"""Differential-drive robot: limits, path-following command, safe-stop rule, mechanical power.

Stop rule (same model as utils.vlm_data.Safety): while the next action is unknown, the robot commands
a brake as soon as
    s_boundary - s <= v t_act + v^2 / (2 a) + margin
and every command takes effect t_act later. So an answer that arrives within tau(v) after the trigger
never makes the robot slow down; a later one costs a stop-and-go.
"""
from dataclasses import dataclass

import numpy as np

from methods.loco import DaroMotor


@dataclass
class DiffDrive:
    track: float = 0.4          # wheel separation [m]
    v_wheel_max: float = 3.0    # [m/s] per wheel
    a_max: float = 2.0          # [m/s^2]
    a_lat_max: float = 1.5      # [m/s^2]
    v_turn: float = 0.8         # [m/s] at a 90-degree corner
    t_act: float = 0.05         # [s]
    margin: float = 0.5         # [m]
    radius: float = 0.25        # [m]
    mech: tuple = (0.10893, 1.14005, 1.1625)   # c3, c1, c0 of the DARO motor model (methods/loco.py)
    model: str = "diff_drive"

    @classmethod
    def from_cfg(cls, c):
        return cls(**{k: (tuple(v) if k == "mech" else v) for k, v in c.items()})

    @property
    def a(self):
        return self.a_max

    def p_mech(self, v, acc=0.0):
        """Drive power [W]: the DARO motor model (methods/loco.py) with these polynomial coefficients."""
        return float(DaroMotor.from_mech(self.mech).p(abs(v), acc))

    def stop_dist(self, v):
        return v * self.t_act + v ** 2 / (2 * self.a_max) + self.margin

    def corner_speed(self, angle):
        """Speed limit at a route vertex turning by `angle` [rad] (v_turn at 90 degrees)."""
        return self.v_turn * np.sqrt(np.pi / 2 / max(angle, 1e-3))

    def wheel_limit(self, v, kappa):
        """Largest |v| <= v such that both wheels stay within v_wheel_max on curvature kappa."""
        return min(v, self.v_wheel_max / (1 + abs(kappa) * self.track / 2))

    @staticmethod
    def wheels(v, omega, track):
        return v - omega * track / 2, v + omega * track / 2


def pure_pursuit(path, s, x, y, th, v):
    """Curvature towards the point a lookahead distance ahead on the path."""
    Ld = 0.4 + 0.4 * abs(v)
    tx, ty = path.pos(min(s + Ld, path.length))[0]
    alpha = np.arctan2(ty - y, tx - x) - th
    return 2 * np.sin(alpha) / Ld

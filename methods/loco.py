"""Locomotion (drive-train) power model for EnVE Phase 5C: the DARO motor model.

Adopted by user decision (2026-12-05). Same form and coefficients as DARO envs/robot_env.py
(motor_power_cold / motor_temp_rise_ss / motor_power, RobotParams defaults):

    P_cold(v, a) = b0 + b1 v + b2 v^2 + b3 v^3 + k_a |a| v                      [W], v in m/s, a in m/s^2
    P(v, a)      = P_cold(v, a) (1 + beta dT),   dT_ss = h P_cold / max(G - beta P_cold, 0.2 G)

    b0 = 1.1625 W, b1 = 1.14005 W s/m, b2 = 0, b3 = 0.10893 W s^3/m^3, k_a = 1.5 W s^2/m^2,
    h = 0.3, beta = 0.0025 /K, G = 0.15 W/K (steady-state winding temperature, as DARO's planners use).

Standstill (v = 0) draws b0. The model covers the drive train only: the compute board (Jetson VDD_IN) is
accounted separately, so its idle power is not counted twice.

Provenance: the steady-speed polynomial (b0, b1, b3) is a fit to measurements on the lab's real robot (confirmed
by the user, 2026-12-06), valid for 0.5-5.0 m/s. The raw data and fitting procedure are not in this repository. DARO's header calls the
acceleration (k_a) and thermal (h, beta, G) terms illustrative; whether they were measured too is still open.
In the periodic studies the acceleration term enters only through the ramp energy of speed changes and the thermal
factor is below 1 %, so the steady-speed fit carries the drive energy.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class DaroMotor:
    b0: float = 1.1625          # W
    b1: float = 1.14005         # W s / m
    b2: float = 0.0             # W s^2 / m^2
    b3: float = 0.10893         # W s^3 / m^3
    k_a: float = 1.5            # W s^2 / m^2 (acceleration term, illustrative in DARO)
    thermal: bool = True        # DARO default motor_thermal_loss = True
    heat_frac: float = 0.3      # h
    beta: float = 0.0025        # 1 / K
    G: float = 0.15             # W / K

    def p_cold(self, v, a=0.0):
        v = np.maximum(0.0, np.asarray(v, float))
        return self.b0 + self.b1 * v + self.b2 * v ** 2 + self.b3 * v ** 3 + self.k_a * np.abs(a) * v

    def temp_rise_ss(self, p_cold):
        pc = np.maximum(0.0, np.asarray(p_cold, float))
        return self.heat_frac * pc / np.maximum(self.G - self.beta * pc, 0.2 * self.G)

    def p(self, v, a=0.0):
        """Electrical drive power [W] at speed v, acceleration a (steady-state winding temperature)."""
        pc = self.p_cold(v, a)
        return pc * (1.0 + self.beta * self.temp_rise_ss(pc)) if self.thermal else pc

    def ramp_extra(self, v0, v1):
        """Extra energy [J] of the acceleration term over a speed change v0 -> v1 (any constant |a|):
        integral of k_a |a| v dt = k_a |v1^2 - v0^2| / 2 (thermal factor of the end speed)."""
        e = self.k_a * abs(v1 ** 2 - v0 ** 2) / 2
        return e * (1.0 + self.beta * self.temp_rise_ss(self.p_cold(max(v0, v1)))) if self.thermal else e

    def with_base(self, b0):
        return replace(self, b0=b0)

    @classmethod
    def from_mech(cls, mech):
        """From the legacy (c3, c1, c0) polynomial tuple of env_hil/config.yaml; other DARO terms default."""
        c3, c1, c0 = mech
        return cls(b0=c0, b1=c1, b3=c3)

    def best_speed(self, p_extra, lo=0.05, hi=10.0):
        """Speed minimising (p_extra + P(v)) / v [J/m] on [lo, hi] (unimodal; bounded Brent).
        Without the thermal term this is the closed form ((p_extra + b0) / (2 b3))^(1/3) when b2 = 0."""
        from scipy.optimize import minimize_scalar
        r = minimize_scalar(lambda v: (p_extra + float(self.p(v))) / v, bounds=(lo, hi), method="bounded",
                            options=dict(xatol=1e-6))
        return float(r.x)


DARO = DaroMotor()

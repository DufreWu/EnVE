"""2-D LiDAR and footprint collision check on the scenario grid.

An object blocks the scan if it spans the scan height (hanging signs above it are not seen); for the
footprint, everything that reaches below the robot's height counts.
"""
import numpy as np

from env_hil.scenario import CELL


def occupancy(scn, z_lo, z_hi=None):
    """Boolean grid: wall, or an object overlapping [z_lo, z_hi] (z_hi=None: the single height z_lo)."""
    z_hi = z_lo if z_hi is None else z_hi
    occ = scn.grid == 0
    for k, o in enumerate(scn.objects, 1):
        if o.z[0] <= z_hi and o.z[1] >= z_lo:
            occ |= scn.grid == k
    return occ


class Lidar:
    def __init__(self, scn, beams=360, range=12.0, height=0.3, step=0.05):
        self.scn, self.occ = scn, occupancy(scn, height)
        self.ang = np.linspace(-np.pi, np.pi, int(beams), endpoint=False)
        self.r = np.arange(step, range + 1e-9, step)
        self.range = range

    def scan(self, x, y, th):
        """Ranges [m] per beam (angle relative to the heading, -pi..pi); range = no return."""
        a = th + self.ang
        px = x + np.cos(a)[:, None] * self.r[None]
        py = y + np.sin(a)[:, None] * self.r[None]
        i = ((px - self.scn.x0) / CELL).astype(int)
        j = ((py - self.scn.y0) / CELL).astype(int)
        ny, nx = self.occ.shape
        inside = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        hit = ~inside
        hit[inside] = self.occ[j[inside], i[inside]]
        first = np.where(hit.any(1), hit.argmax(1), -1)
        return np.where(first >= 0, self.r[np.maximum(first, 0)], self.range)


class Footprint:
    def __init__(self, scn, radius=0.25, height=0.5):
        self.scn, self.occ = scn, occupancy(scn, 0.0, height)
        k = int(np.ceil(radius / CELL))
        di, dj = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
        keep = np.hypot(di, dj) * CELL <= radius
        self.di, self.dj = di[keep], dj[keep]

    def collides(self, x, y):
        i = int((x - self.scn.x0) / CELL) + self.di
        j = int((y - self.scn.y0) / CELL) + self.dj
        ny, nx = self.occ.shape
        if (i < 0).any() or (i >= nx).any() or (j < 0).any() or (j >= ny).any():
            return True
        return bool(self.occ[j, i].any())

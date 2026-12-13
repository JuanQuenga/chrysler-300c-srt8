from optics import *
import sys
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator


class Hull:
    def __init__(self, label="fit-", step=5, sigma=1):
        self.step = step
        self.grid = np.load(WORK / (label + "hull.npy"), mmap_mode="r")
        self.ox = np.array([-100.0, 0, -100])
        self.coords = [np.arange(n) * step + o for o, n in zip(self.ox, self.grid.shape)]
        self.fn = RegularGridInterpolator(
            self.coords, self.grid, bounds_error=False, fill_value=-800
        )
        self.bounds = [None, None, None]

    def __call__(self, P):
        q = np.asarray(P).copy()
        q[..., 1] = abs(q[..., 1])
        return self.fn(q) / 8

    def field(self, axis, last=True):
        u = np.moveaxis(self.grid, axis, -1)
        j = (
            u.shape[-1] - np.argmax(u[..., ::-1] > 0, axis=-1) - 1
            if last
            else np.argmax(u > 0, axis=-1)
        )
        v = np.take_along_axis(u, j[..., None], axis=-1)[..., 0].astype(float)
        b = np.take_along_axis(
            u, np.clip(j[..., None] + (1 if last else -1), 0, len(self.coords[axis]) - 1), axis=-1
        )[..., 0].astype(float)
        return np.where(
            v > 0,
            (j + (1 if last else -1) * v / (v - b).clip(0.001)) * self.step + self.ox[axis],
            np.nan,
        )


if __name__ == "__main__":
    h = Hull()
    wide = h.field(1)
    top = h.field(2)
    xs = np.array(
        [
            200,
            300,
            450,
            650,
            865,
            1100,
            1310,
            1550,
            1800,
            2020,
            2250,
            2500,
            2750,
            2930,
            3130,
            3300,
            3500,
            3650,
            3900,
            4150,
            4400,
            4540,
            4650,
            4800,
        ]
    )
    print("X  sections at z = 200 300 400 550 700 800 900 980 1060 1140 1250 1320 1360 roof center")
    zs = (
        np.array([200, 300, 400, 550, 700, 800, 900, 980, 1060, 1140, 1250, 1320, 1360]) + 100
    ) // 5
    for x in xs:
        u = (x + 100) // 5
        print(
            "%4d" % x,
            " ".join(
                "%4.0f" % v if np.isfinite(v) else "   -" for v in np.r_[wide[u, zs], top[u, 0]]
            ),
        )

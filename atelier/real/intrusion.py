"""Locate any interior components visible without passing through closed glazing."""

from quick import *
import sys


def audit(model, mask, ids=range(25), width=960):
    names = set(p.group for p in read_model(mask).items)
    tr = Tracer(quickscene(model, True), shade=False)
    q = [j for j, name in enumerate(tr.groups) if name.split(" · ")[0] in names]
    for i in ids:
        z, n, g = tr.trace(C[i], width, width * 3 // 4, normals=True)
        y, x = np.where(np.isin(g, q))
        if not len(y):
            continue
        bad, cnt = np.unique(g[y, x], return_counts=True)
        for j, k in zip(bad, cnt):
            yy, xx = np.where(g == j)
            if k <= 2:
                continue
            px = np.rint(
                np.array([xx.min(), yy.min(), xx.max(), yy.max()]) * 1440.0 / width
            ).astype(int)
            xyz = (
                position(C[i])
                + rays(C[i], (np.array([xx[0], yy[0]]) + 0.5) * 1440.0 / width - 0.5)
                * z[yy[0], xx[0]]
            )
            print(i, k, tr.groups[j], px, np.rint(xyz).astype(int))


if __name__ == "__main__":
    audit(sys.argv[1], sys.argv[2], list(map(int, sys.argv[3:])) or range(25))

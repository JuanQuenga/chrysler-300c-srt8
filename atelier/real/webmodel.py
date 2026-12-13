"""Pack normals, named parts, PBR finishes and baked visibility for the viewer."""

from quick import read_model, WORK, np, Path
import sys


def deliver(src, dest):
    m = read_model(src)
    with np.load(WORK / (src + "-ao.npz")) as ao:
        m.glb(Path(dest), ao)
    print(dest, round(Path(dest).stat().st_size * 1e-6, 2), "MB")


if __name__ == "__main__":
    deliver(*sys.argv[1:])

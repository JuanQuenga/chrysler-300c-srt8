"""Audit actual referenced triangles, including normals, winding and model extents."""

from quick import *
from collections import Counter


def summary(scene, out=None):
    rows = []
    mins = []
    maxs = []
    for label, key, v, f, n, _ in scene:
        if not np.all(np.isfinite(v)) or not np.all(np.isfinite(n)):
            raise ValueError(label)
        i, j, k = f.T
        assert i.max() < len(v) and k.max() < len(v) and j.max() < len(v) and f.min() >= 0
        a = cross(v[j] - v[i], v[k] - v[i])
        area = 0.5 * norm(a)
        dotp = dot(unit(a), unit(n[i] + n[j] + n[k]))
        used = np.unique(f.ravel())
        fail = abs(norm(n[used]) - 1.0) > 0.001
        bad = (dotp < -0.06) & (area > 0.001)
        mins.append(v[used].min(0))
        maxs.append(v[used].max(0))
        rows.append(
            {
                "name": label,
                "key": key,
                "vertices": int(len(used)),
                "triangles": len(f),
                "zeroArea": int((area <= 1.0e-9).sum()),
                "nonunit": int(fail.sum()),
                "inversions": int(bad.sum()),
                "maxInvertedArea": round(float(area[bad].max(initial=0.0)), 5),
                "invertedArea": round(float(area[bad].sum()), 5),
                "mm2": round(float(area.sum()), 4),
            }
        )
    total = {
        k: sum((r[k] for r in rows))
        for k in [
            "vertices",
            "triangles",
            "zeroArea",
            "nonunit",
            "inversions",
            "invertedArea",
            "mm2",
        ]
    }
    total.update(
        {"min": np.min(mins, 0).tolist(), "max": np.max(maxs, 0).tolist(), "meshes": len(rows)}
    )
    data = {"totals": total, "parts": rows}
    print(total)
    if out:
        out.write_text(json.dumps(data, indent=1))
    return data


def defects(src):
    if isinstance(src, (Path, str)) and str(src).endswith(".glb"):
        sys.path.insert(0, "atelier")
        import geometry_io

        scene = geometry_io.read(src)
    else:
        scene = read_model(src).scene()
    d = summary(scene, WORK / (Path(src).stem + "-integrity.json"))
    for title in ["nonunit", "invertedArea"]:
        print(title)
        for r in sorted(d["parts"], key=lambda a: -a[title])[:15]:
            if r[title] > 0:
                print(
                    r["name"],
                    r["inversions"],
                    r["nonunit"],
                    round(r["invertedArea"], 2),
                    round(100.0 * r["invertedArea"] / max(0.001, r["mm2"]), 4),
                )


if __name__ == "__main__":
    defects(sys.argv[1])

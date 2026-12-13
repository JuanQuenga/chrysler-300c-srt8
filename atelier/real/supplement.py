"""Apply the same fixed camera framing and 50% overlay to the close photos and second car."""

from review import *
from shutil import copyfile


def aux(r, folders=None, loud=False):
    target = ROOT / f"round{r}"
    if folders is None:
        folders = {f"blue{r}": range(71, 77), f"mac{r}": [25, 26], f"shop{r}": [48, 60, 61]}
        if r >= 7:
            folders[f"shop{r}"] = [48, 53, 60, 61]
            folders[f"showroom{r}"] = range(90, 99)
    for source, indices in folders.items():
        done = []
        for i in indices:
            file = WORK / source / f"{i:02}.png"
            if not file.exists():
                if loud:
                    print("Missing", i, file)
                continue
            im = Image.open(file)
            pair(target, i, im)
            done.append(i)
        if done == list(indices):
            overview(target, done, 780, 294, target / ("overview-" + source + ".jpg"), "pair")
        print(source, done, flush=True)


if __name__ == "__main__":
    aux(int(sys.argv[1]), loud=True)

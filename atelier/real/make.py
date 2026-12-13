"""Assemble the rebuild exclusively from production-car profiles. Coordinates in mm."""

import argparse
from forge import Model, WORK
import flanks, canopy, hood, fascia, brightwork, optics_front, stern, apron, ruby, emblem, fittings, corners
import splash, wiping, chairs, instruments, salon, runninggear


def build(shop=False, formed=True):
    m = Model()
    flanks.full(m)
    splash.build(m)
    for module in [
        canopy,
        hood,
        wiping,
        fascia,
        brightwork,
        optics_front,
        stern,
        apron,
        ruby,
        emblem,
        fittings,
    ]:
        module.build(m)
    corners.build(m, shop=shop)
    k = Model()
    for module in [chairs, instruments, salon]:
        module.build(k)
    salon.clear_tubs(k)
    k.save(WORK / "inside.pkl")
    m.items.extend(k.items)
    runninggear.build(m)
    if formed:
        from foreform import adjust

        adjust(m)
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", nargs="?", default="full")
    p.add_argument("--shop", action="store_true")
    p.add_argument(
        "--raw", action="store_true", help="save the uncorrected die for local forming studies"
    )
    p.add_argument("--no-glb", action="store_true")
    a = p.parse_args()
    m = build(shop=a.shop, formed=not a.raw)
    m.audit()
    m.save(WORK / (a.name + ".pkl"))
    if not a.no_glb:
        m.glb(WORK / (a.name + ".glb"))

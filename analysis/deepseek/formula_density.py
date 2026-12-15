"""Why the subformula explanation score saturates: subformula-grid density vs peak tolerance."""
import itertools
import re

MONO = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.9949146196,
        "P": 30.97376163, "S": 31.97207100, "F": 18.99840322, "Cl": 34.96885268,
        "Br": 78.9183371, "I": 126.904473, "Si": 27.9769265325}


def parse(f):
    return {e: int(n) if n else 1 for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", f)}


def density(formula, lo=100.0, hi=600.0):
    d = parse(formula)
    els = [e for e in d if e != "H"]
    n = 1
    for e in els:
        n *= d[e] + 1
    span = hi - lo
    spacing = span / max(n, 1)
    # tolerance in Da at a few m/z
    print(f"{formula:22s} heavy-el combos {n:9,d}  mean spacing over {span:.0f} Da {spacing*1000:8.2f} mDa")
    for mz in (200, 400, 600):
        tol = mz * 10e-6
        print(f"     at m/z {mz}: 10 ppm tolerance = {tol*1000:.2f} mDa -> "
              f"{'every peak explainable' if spacing <= tol else 'gaps remain'}")


for f in ("C20H20FN3O3", "C19H22N2O3", "C17H21N3O3", "C20H23N3O2S", "C25H21O3", "C14H18BrN5O2"):
    density(f)
    print()

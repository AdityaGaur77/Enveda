"""How often is a scorer constant / missing inside its same-formula group on the bench?"""
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis" / "deepseek"))
from p514_bench2 import build  # noqa: E402

mols = build(25)
for col in ("glacier", "metfrag"):
    groups = const = miss = partial = total = 0
    for m in mols:
        sc = m["sc"][col]
        seen = {}
        for i, f in enumerate(m["fms"]):
            seen.setdefault(f, []).append(sc.get(m["smis"][i]))
        for f, vals in seen.items():
            if len(vals) < 2:
                continue
            total += 1
            good = [v for v in vals if v is not None]
            if not good:
                miss += 1
            elif len(good) < len(vals):
                partial += 1
            elif len(set(good)) == 1:
                const += 1
            else:
                groups += 1
    print(f"{col:8s} groups>=2: {total}  informative: {groups}  constant: {const}  "
          f"all-missing: {miss}  partly-missing: {partial}")
    print(f"         share informative {groups / max(total, 1):.1%}")

# molecules with no glacier score at all
nogrp = sum(1 for m in mols if not any(v is not None for v in m["sc"]["glacier"].values()))
print(f"molecules with no glacier score at all: {nogrp}/{len(mols)}")

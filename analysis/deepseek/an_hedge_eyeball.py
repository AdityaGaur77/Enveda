"""Eyeball fired rows: winners, no-ops, and where the swap-in came from."""
import json, sys
import numpy as np
sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")
import an_hedge_eval as E

W = E.W
d = json.loads((W / "an_hedge_b_warm.json").read_text(encoding="utf-8"))
rows = [r for r in d["rows"] if r["status"] == "ok"]
pool = sorted({str(x) for r in rows for x in r["merged25"]})
F = E.fps(pool)
mols = []
for r in rows:
    ids = [str(x) for x in r["ids25"]]
    tsmi = [str(x) for x in r["merged25"]]
    tans = {}
    for i in range(min(12, len(tsmi))):
        for j in range(i + 1, min(12, len(tsmi))):
            v = E.tan(F.get(tsmi[i]), F.get(tsmi[j]))
            if v is not None:
                tans[(i, j)] = v
    mols.append(dict(key=str(r["key"]), ids=ids, tsmi=tsmi, kinds=r["kinds"], tans=tans,
                     truth_id=r.get("truth_id"), truth=int(r["truth_rank"]), n_new=int(r["n_new"]),
                     half=E.half(str(r["key"])), tan12=tans.get((0, 1))))
elig = [m for m in mols if m["n_new"] >= 1 and len(m["ids"]) >= 2]

fired_info = []
for m in elig:
    order = E.apply_arm(m, "h2swap", 0.55, 0.5)
    if order is None:
        continue
    tid = m["ids"].index(m["truth_id"]) if m["truth_id"] in m["ids"] else -1
    ship = m["truth"]
    arm = order.index(tid) + 1 if tid >= 0 else 0
    # which original index got swapped into rank 2?
    src = order[1]
    fired_info.append(dict(key=m["key"], tan12=round(m["tan12"], 3), ship=ship, arm=arm,
                           src_orig=src, src_kind=m["kinds"][src],
                           r2_kind=m["kinds"][1], d=round((1/arm if 1<=arm<=25 else 0) - (1/ship if 1<=ship<=25 else 0), 4)))
print("fired", len(fired_info))
from collections import Counter
print("swap-in source kind:", Counter(x["src_kind"] for x in fired_info))
print("swap-in source original rank:", Counter(x["src_orig"] + 1 for x in fired_info))
print("r2 kind:", Counter(x["r2_kind"] for x in fired_info))
print()
print("winners:")
for x in fired_info:
    if x["d"] > 0:
        m = next(m for m in mols if m["key"] == x["key"])
        print(" ", x["key"], "tan12", x["tan12"], "ship", x["ship"], "-> arm", x["arm"],
              "swap-in orig rank", x["src_orig"] + 1, x["src_kind"])
        print("    top6 tans to r1:", {j + 1: round(m["tans"][(0, j)], 2) for j in range(1, 6) if (0, j) in m["tans"]})
        print("    kinds:", m["kinds"][:6])
print()
print("no-ops with truth present (ship==arm, truth in list):", sum(1 for x in fired_info if x["d"] == 0 and x["ship"] > 0))
print("no-ops with truth absent:", sum(1 for x in fired_info if x["d"] == 0 and x["ship"] == 0))
neg = [x for x in fired_info if x["d"] < 0]
print("negatives:", neg)

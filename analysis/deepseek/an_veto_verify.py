import json
from pathlib import Path
from collections import Counter

import numpy as np
import an_veto_eval as ev

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")

for nm in ("an_veto_a_warm.json", "an_veto_a_cold.json"):
    d = json.loads((W / nm).read_text(encoding="utf-8"))
    rr = [r["truth_rank_base"] for r in d["rows"]]
    print(nm, "rank histogram", dict(sorted(Counter(rr).items())))
    print("   mrr", np.mean([1 / r if 1 <= r <= 25 else 0 for r in rr]))

g = (0.0, 0.0, 4.0, -9.0, 1)
B, Aw, Ac = ev.load("an_veto_b_warm.json"), ev.load("an_veto_a_warm.json"), ev.load("an_veto_a_cold.json")
for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
    f = [p for p in pop if ev.fires(p, g)]
    print(f"\n{nm} pooled z1>=4 fires {len(f)}")
    print("  by base bucket:", dict(sorted(Counter(p["base"] for p in f).items())))
    print("  wins(base!=1,truth):", sum(p["win"] for p in f),
          " losses(base1,!truth):", sum(p["loss"] for p in f),
          " ties:", sum(p["tie"] for p in f))
    print("  tie composition: base1&truth:", sum(1 for p in f if p["base"] == 1 and p["truth_c"]),
          " base!=1&!truth:", sum(1 for p in f if p["base"] != 1 and not p["truth_c"]))
    print("  delta values of ties:", sorted(set(round(p["d"], 4) for p in f if p["tie"])))
    absent = [p for p in pop if p["base"] == 0]
    fa = [p for p in absent if ev.fires(p, g)]
    print(f"  absent rows {len(absent)} fired {len(fa)} = {len(fa)/max(len(absent),1):.3f}")

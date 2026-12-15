import json, pickle, sys
import pandas as pd
from pathlib import Path
W = Path("analysis/deepseek/work")

# 1. meta of score packs
for f in ("r5_scores_300.pkl", "r5_scores_1000.pkl"):
    d = pd.read_pickle(W / f)
    m = d.get("meta", {})
    print(f, "rows", len(d["rows"]), "meta", {k: m.get(k) for k in ("depth", "wall", "per_query", "n_done")})

# 2. iso_multispec + crossmode scores
for f in ("iso_multispec_scores.json", "iso_crossmode_scores.json", "iso_prop_scores.json"):
    p = W / f
    if p.exists():
        j = json.loads(p.read_text(encoding="utf8"))
        print("\n==", f, type(j))
        if isinstance(j, dict):
            print("keys:", list(j.keys())[:20])
            for k in list(j.keys())[:3]:
                v = j[k]
                print(" ", k, "->", str(v)[:400])
        else:
            print(str(j)[:800])

import json
import pickle
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
for slug in ("p531r2b", "p531r2d", "p531r2x"):
    p = next((ROOT / "kaggle" / slug).glob("*.ipynb"))
    b = json.loads(p.read_text(encoding="utf8"))
    s = "".join(b["cells"][41]["source"])
    out = W / f"n1_{slug}_cell41.py"
    out.write_text(s, encoding="utf8")
    print(slug, len(s), out)

for name in ("r5_scores_300.pkl", "r5_scores_300_extra.pkl", "r5_scores_1000.pkl"):
    obj = pd.read_pickle(W / name)
    rows = obj["rows"]
    print(name, "top keys", list(obj), "rows", len(rows), "row keys", list(rows[0]),
          "sizes", {k: len(rows[0][k]) for k in ("keys", "smiles", "v10", "v9", "cp", "v11", "san") if k in rows[0]})

hold = set((ROOT / "research/r1213/ft/hold_keys.txt").read_text().split())
clean = set(pd.read_parquet(W / "r5_clean150.parquet").key.astype(str))
print("hold", len(hold), "clean150", len(clean), "clean not hold", sorted(clean - hold), "hold not clean", len(hold - clean))
for name in ("r5_scores_300.pkl", "r5_scores_300_extra.pkl", "r5_scores_1000.pkl"):
    rows = pd.read_pickle(W / name)["rows"]
    keys = {str(r["qk"]) for r in rows}
    print(name, "unique", len(keys), "in clean", len(keys & clean), "in hold", len(keys & hold),
          "clean missing", len(clean - keys))

for name in ("r5_queries.parquet", "r5_queries2.parquet", "r5_queries2_all.parquet", "r5_queries2_extra.parquet",
             "r5_extra_queries.parquet", "r5_spectra.parquet", "r5_pool_cands2_all.parquet", "r5_pool_cands_tims.parquet"):
    p = W / name
    if p.exists():
        d = pd.read_parquet(p)
        print(name, d.shape, list(d.columns))
        print(d.head(2).to_string(index=False, max_cols=20))

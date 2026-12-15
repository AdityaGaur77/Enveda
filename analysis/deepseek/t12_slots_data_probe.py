"""Small schema probe for the frozen r5-clean inputs; no model execution."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
clean = pd.read_parquet(W / "r5_clean150.parquet")
hold = set((ROOT / "research/r1213/ft/hold_keys.txt").read_text().split())
print("clean shape", clean.shape, "columns", clean.columns.tolist())
print(clean.head(3).to_string(index=False))
print("clean keys unique", clean.key.astype(str).nunique(), "subset hold", set(clean.key.astype(str)) <= hold, "hold", len(hold))
for name in ("r5_scores_300.pkl", "r5_scores_1000.pkl", "r5_pool_cands2_all.parquet", "r5_scorekeys.parquet"):
    p = W / name
    if p.suffix == ".pkl":
        obj = pd.read_pickle(p)
        print("\n", name, type(obj), obj.keys() if isinstance(obj, dict) else None)
        rows = obj["rows"] if isinstance(obj, dict) else obj
        print("rows", len(rows), "first fields", list(rows[0]))
        r = next(r for r in rows if str(r.get("qk")) in set(clean.key.astype(str)))
        print("selected qk", r["qk"])
        for k, v in r.items():
            try:
                n = len(v)
            except Exception:
                n = None
            if isinstance(v, (str, int, float, bool)) or v is None:
                desc = repr(v)
            else:
                desc = f"{type(v).__name__}(len={n})"
            print(" ", k, desc)
        for k in ("keys", "smiles"):
            print(k, "first5", [str(x) for x in r[k][:5]])
    else:
        import pyarrow.parquet as pq
        f = pq.ParquetFile(p)
        print("\n", name, "rows", f.metadata.num_rows, "schema", f.schema_arrow)
        print(pd.read_parquet(p).head(3).to_string(index=False))

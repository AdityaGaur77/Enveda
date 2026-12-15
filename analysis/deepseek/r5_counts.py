import pandas as pd, os
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
for f in ("r5_queries.parquet", "r5_spectra.parquet", "r5_queries2_all.parquet", "r5_pool_cands2_all.parquet"):
    p = W + f
    if not os.path.exists(p):
        print(f, "missing"); continue
    d = pd.read_parquet(p)
    print(f, d.shape, "cols", list(d.columns)[:10])
    for c in ("qk", "key", "score_key", "formula"):
        if c in d.columns:
            print("   ", c, "nunique", d[c].nunique())
lk = W + "r5_leak_scored.txt"
if os.path.exists(lk):
    keys = [l.split()[0].strip() for l in open(lk) if l.strip()]
    print("leak_scored lines", len(keys), "unique", len(set(keys)))
print("keys files:")
import glob
for f in sorted(glob.glob(W + "r5_deep1000_keys.txt")):
    print(f, len([l for l in open(f) if l.strip()]))

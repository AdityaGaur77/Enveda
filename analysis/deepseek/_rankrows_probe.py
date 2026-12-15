import glob
import json
import os

import pandas as pd

ROOT = r"C:\Users\adity\Downloads\Enveda"

files = sorted(glob.glob(os.path.join(ROOT, "work", "out_*", "rank_rows.parquet")))
print("rank_rows files:", len(files))
for p in files[:20]:
    df = pd.read_parquet(p, columns=["mid", "formula", "final_rank", "is_truth"])
    print(f"  {os.path.relpath(p, ROOT):44s} rows {len(df):6d} mols {df.mid.nunique():5d} "
          f"cols {list(df.columns)}")

df = pd.read_parquet(files[0], columns=["mid"])
mids = sorted(df.mid.astype(str).unique())[:8]
print("\nsample mids:", mids)

# do these mids exist in the isobench bench.json (spectra available)?
b = json.load(open(os.path.join(ROOT, r"work\isobench\bench.json"), encoding="utf-8"))
bmids = {m["mid"] for m in b}
hit = sum(1 for m in mids if m in bmids)
print("bench.json mid matches (of first 8):", hit)

# do they match test.parquet molecule ids?
tp = pd.read_parquet(os.path.join(ROOT, "data", "test.parquet"), columns=["molecule_id"])
tm = set(tp.molecule_id.astype(str))
print("test.parquet matches:", sum(1 for m in mids if m in tm), "/", len(mids))

# all mids across files vs bench
allm = set()
for p in files:
    d = pd.read_parquet(p, columns=["mid"])
    allm |= set(d.mid.astype(str).unique())
print("\ntotal unique mids across rank_rows:", len(allm))
print("in bench.json:", sum(1 for m in allm if m in bmids))
print("in test.parquet:", sum(1 for m in allm if m in tm))

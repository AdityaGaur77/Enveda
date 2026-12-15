import json, pyarrow.parquet as pq, pandas as pd

nb = json.load(open("kaggle/p524/casmi26-p524.ipynb", encoding="utf-8"))
for i in [0, 37, 38, 39, 40, 42, 44]:
    print(f"=== p524 CELL {i} ===")
    print("".join(nb["cells"][i]["source"]))

rom = json.load(open("ref_notebooks/1205/romantamrazov_casmi-2026-spectral-parallax/casmi-2026-spectral-parallax.ipynb", encoding="utf-8"))
print("=== romantamrazov CELL 41 ===")
print("".join(rom["cells"][41]["source"]))

for path in ["data/test.parquet", "data/train.parquet", "work/out_v69-fair0/rank_rows.parquet", "work/out_v69-fair0/eng1_rows.parquet"]:
    pf = pq.ParquetFile(path)
    print(f"\n=== SCHEMA {path} (rows={pf.metadata.num_rows}) ===")
    print(pf.schema)

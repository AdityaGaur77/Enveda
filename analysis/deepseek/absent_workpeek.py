import json
import pathlib

import pandas as pd

W = pathlib.Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")

for f in ["big_depth_population.parquet", "big_depth_windows.parquet",
          "big_presence_stage1_mols.parquet", "big_presence_stage2_mols.parquet"]:
    p = W / f
    d = pd.read_parquet(p)
    print(f"\n=== {f}  {d.shape}")
    print(list(d.columns))
    print(d.head(3).to_string())

for f in ["adduct1_gain.json", "adduct1_rankrows.json", "adduct1_train.json", "adduct1_test.json",
          "big_depth_bench.json", "big_presence_stage1.json", "big_presence_stage2.json",
          "big_presence_stage4.json", "big_identity_residual.json", "big_identity_canon.json"]:
    p = W / f
    if not p.exists():
        print(f"\n=== {f} MISSING")
        continue
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"\n=== {f} parse error {e}")
        continue
    s = json.dumps(obj, indent=1)
    print(f"\n=== {f} ({len(s)} chars)\n{s[:2500]}")

import glob
import json
import os

import pandas as pd

ROOT = r"C:\Users\adity\Downloads\Enveda"

# 1. find MassSpecGym files
hits = []
for pat in [r"ext\massspecgym\*", r"ext\*massspecgym*", r"data\*massspecgym*", r"data\*msg*",
            r"ext\*msg*\*"]:
    hits += glob.glob(os.path.join(ROOT, pat))
print("candidate files:")
for h in sorted(set(hits)):
    try:
        print(f"  {os.path.getsize(h):>12} {h}")
    except OSError:
        pass

# 2. load keys from each tsv/parquet/csv
msg_keys = set()
for h in sorted(set(hits)):
    ext = os.path.splitext(h)[1].lower()
    try:
        if ext in (".tsv", ".csv"):
            df = pd.read_csv(h, sep="\t" if ext == ".tsv" else ",", nrows=3)
            print(f"\n{h}: cols {list(df.columns)[:20]}")
        elif ext == ".parquet":
            df = pd.read_parquet(h)
            print(f"\n{h}: cols {list(df.columns)[:20]} rows {len(df)}")
            kc = [c for c in df.columns if "inchikey" in c.lower()]
            for c in kc:
                keys = set(df[c].dropna().astype(str).str[:14])
                print(f"  {c}: {len(keys)} unique ik14")
                msg_keys |= keys
    except Exception as e:
        print(f"\n{h}: ERROR {e!r}")
print("\ntotal MSG ik14 keys loaded:", len(msg_keys))

# 3. the 19 glsim truths
res = json.load(open(os.path.join(ROOT, r"analysis\deepseek\out_class3\glsim_rank.json"), encoding="utf-8"))
import sys
sys.path.insert(0, os.path.join(ROOT, "analysis", "deepseek"))
import vt_lib as L

leaky, clean = [], []
for r in res:
    ik = L.ik14_plain(r["truth"])
    (leaky if ik in msg_keys else clean).append((r["molecule"], ik, r["cos"], r["cos_rank"], r["fused_rank"]))
print(f"\nglsim truths: {len(res)} | in MassSpecGym: {len(leaky)} | leak-free: {len(clean)}")
print("\nLEAKY (drop):")
for x in leaky:
    print("  ", x)
print("\nCLEAN subset (report these):")
cr = [x for x in clean]
import numpy as np
print(f"  cos_rank<=3: {sum(1 for x in cr if x[3] <= 3)}/{len(cr)} median {np.median([x[3] for x in cr]) if cr else '-'}")
print(f"  fused<=3:    {sum(1 for x in cr if x[4] <= 3)}/{len(cr)} median {np.median([x[4] for x in cr]) if cr else '-'}")
for x in clean:
    print("  ", x)
json.dump(dict(msg_keys_n=len(msg_keys), n=len(res), leaky=len(leaky), clean=len(clean),
               clean_rows=[dict(molecule=x[0], ik=x[1], cos=x[2], cos_rank=x[3], fused_rank=x[4]) for x in clean]),
          open(os.path.join(ROOT, r"analysis\deepseek\out_class3\glsim_leakcheck.json"), "w"), indent=1)

import json
import os

ROOT = r"C:\Users\adity\Downloads\Enveda"

for rel in [r"ext\ahmedberatozer__casmi26-v3-models", r"ext\ahmedberatozer__casmi26-fpnet-full1"]:
    p = os.path.join(ROOT, rel)
    print("==", rel)
    if os.path.isdir(p):
        for r, d, files in os.walk(p):
            d[:] = d[:10]
            for f in files[:20]:
                fp = os.path.join(r, f)
                print(f"   {os.path.getsize(fp):>12} {os.path.relpath(fp, p)}")
    else:
        print("   MISSING")

# kit weights for the neural-rerank proxy
for rel in [r"work\nn2\s1", r"analysis\probes\work\run_pool_rerun_e004\ours_bundle",
            r"analysis\probes\work\run_pool_rerun_e004\vt_channel"]:
    p = os.path.join(ROOT, rel)
    print("==", rel)
    if os.path.isdir(p):
        for f in sorted(os.listdir(p)):
            fp = os.path.join(p, f)
            print(f"   {os.path.getsize(fp):>12} {f}" if os.path.isfile(fp) else f"   <dir> {f}")

# a vt_lists record target + molecule ids
vl = json.load(open(os.path.join(ROOT, r"analysis\selfcal\work\npl05c_live\vt_lists.json"), encoding="utf-8"))
print("record mids:", list(vl))
import pandas as pd
tp = pd.read_parquet(os.path.join(ROOT, "data", "test.parquet"), columns=["molecule_id"])
have = [m for m in vl if m in set(tp.molecule_id.values)]
print("records with test.parquet rows:", have)

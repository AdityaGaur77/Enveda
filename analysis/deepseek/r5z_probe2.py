import json, os, glob
import pandas as pd

root = r"C:\Users\adity\Downloads\Enveda"

b = json.load(open(os.path.join(root, "work/r1bench/bench_npc.json")))
x = b[0]
print("bench_npc record keys:", list(x))
print("spectra[0] keys:", list(x["spectra"][0]))
for k, v in x["spectra"][0].items():
    if isinstance(v, list):
        print("  ", k, "list", len(v), v[:5])
    else:
        print("  ", k, "=", v)
print("n spectra per mol (first 20):", [len(m["spectra"]) for m in b[:20]])
print("lib counts:", pd.Series([m["lib"] for m in b]).value_counts().to_dict())

scores = sorted(glob.glob(os.path.join(root, "work/r1bench/scores_*.json")))
mids = set(m["mid"] for m in b)
print("\nscore files vs bench_npc mids:")
for p in scores:
    d = json.load(open(p))
    inter = len(set(d) & mids)
    print(f"  {os.path.basename(p):60s} keys={len(d):5d} inter={inter}")

# judge
rr = pd.read_parquet(os.path.join(root, "work/out_v69-fair0/rank_rows.parquet"))
print("\nrank_rows cols:", list(rr.columns))
print(rr.head(3).to_string()[:2000])

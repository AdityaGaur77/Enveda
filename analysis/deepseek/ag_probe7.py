import pandas as pd
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
truth = set()
for k in (0, 1, 2):
    truth |= set(pd.read_csv(R / f"work/out_v69-fair{k}/sim_truth.csv").mid.astype(str))
print("judge mids", len(truth))
for f in ["work/hardbench/bench_hard_spectra.parquet", "work/hardbench/bench_hard.parquet",
          "work/r1bench/bench.json"]:
    p = R / f
    if not p.exists():
        print("missing", f); continue
    if p.suffix == ".json":
        print(f, "json")
        continue
    d = pd.read_parquet(p)
    print("=" * 20, f, d.shape, list(d.columns)[:20])
    idc = [c for c in d.columns if "molecule" in c or c == "mid"]
    if idc:
        ids = set(d[idc[0]].astype(str))
        print("  ids", len(ids), "judge overlap", len(ids & truth))

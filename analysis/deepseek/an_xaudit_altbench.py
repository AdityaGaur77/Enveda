"""AN-XAUDIT: leak status of the alternative benches for engine-1.

hardbench: bench_hard_mols.truth_smiles_train non-null = truth is a train.parquet structure.
isobench:  features.parquet population source (truth smiles -> train_structs match).
r1bench:   build script already declares 'the public pipeline's FPNet full1 / LightGBM boosters
           saw all of train (never score this bench with them)'; check work/r1bench exists.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
out = {}

ts = pd.read_parquet(ROOT / "work/cache/train_structs.parquet", columns=["inchikey14"])
ik = set(ts.inchikey14)

hb = pd.read_parquet(ROOT / "work/hardbench/bench_hard_mols.parquet",
                     columns=["mid", "key", "sanpier_key", "truth_src", "truth_smiles_train"])
out["hardbench"] = dict(
    n=len(hb),
    truth_smiles_train_nonnull=int(hb.truth_smiles_train.notna().sum()),
    truth_src=hb.truth_src.value_counts().head(8).to_dict(),
)

iso = ROOT / "work/isobench/bench.json"
if iso.exists():
    d = json.loads(iso.read_text(encoding="utf-8"))
    if isinstance(d, dict):
        out["isobench_benchjson_keys"] = list(d.keys())[:20]
        mols = d.get("mols") or d.get("molecules") or []
    else:
        mols = d
    try:
        smis = [m.get("truth") or m.get("smiles") or m.get("truth_smiles") for m in mols][:5000]
        out["isobench"] = dict(n=len(mols), sample=smis[:2])
    except Exception as e:
        out["isobench"] = {"error": repr(e)}

out["r1bench_exists"] = (ROOT / "work/r1bench").exists()
if out["r1bench_exists"]:
    files = sorted(p.name for p in (ROOT / "work/r1bench").glob("*"))
    out["r1bench_files"] = files

print(json.dumps(out, indent=1, default=str)[:3000])

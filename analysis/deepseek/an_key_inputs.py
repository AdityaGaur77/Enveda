"""Inspect AN-KEY inputs compactly."""
import json
import sys
from pathlib import Path

import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")

pop = pd.read_parquet(W / "big_depth_population.parquet")
print("big_depth_population", pop.shape)
print(pop.head(3).to_string(index=False))
print(pop.columns.tolist())

sp = pd.read_parquet(W / "big_depth_tims_spectra.parquet")
print("\nbig_depth_tims_spectra", sp.shape, sp.inchikey14.nunique())

for name in ("an_full_warm.json", "an_full_cold.json"):
    d = json.loads((W / name).read_text(encoding="utf-8"))
    print("\n", name, "keys", list(d.keys()), "rows", len(d.get("rows", [])))
    print("summary", json.dumps(d.get("summary", {}), indent=1)[:4000])
    print("meta", json.dumps({k: v for k, v in d.items() if k not in ("rows", "summary")}, indent=1)[:1500])

print("\nsubmission.csv files under kaggle/ (newest first):")
hits = sorted(ROOT.glob("kaggle/**/submission.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
for p in hits[:20]:
    print(p.relative_to(ROOT), pd.read_csv(p, dtype=str).shape, p.stat().st_mtime)
print("\nsubmission.csv under work/ (newest first):")
hits = sorted(ROOT.glob("work/**/submission.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
for p in hits[:30]:
    print(p.relative_to(ROOT), pd.read_csv(p, dtype=str).shape, p.stat().st_mtime)

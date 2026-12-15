"""Are the four local commit CSVs the same 12 processed lists, or new populations?"""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
paths = [
    "kaggle/nn480-ctrl/out/submission.csv",
    "work/mist_cell_test/submission.csv",
    "work/klogs/casmi26-nn480-v2np/submission.csv",
    "work/sub_casmi26-v52-frag10/submission.csv",
    "kaggle/p487_out/submission.csv",
]
sigs = {}
for rel in paths:
    p = ROOT / rel
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    long_rows = [(str(r.molecule_id), str(r.smiles)) for r in d.itertuples(index=False)
                 if str(r.smiles).count(";") >= 24]
    sig = hashlib.sha256(json.dumps(sorted(long_rows)).encode()).hexdigest()[:16]
    sigs[rel] = dict(n_long=len(long_rows), sig=sig, mtime=str(p.stat().st_mtime))
    print(rel, "long lists", len(long_rows), "sig", sig, "unique mids", len({m for m, _ in long_rows}))

meta = json.loads((ROOT / "kaggle/p524/kernel-metadata.json").read_text(encoding="utf-8"))
print("\np524 metadata:", {k: meta.get(k) for k in ("id", "title", "code_file", "language", "kernel_type")})
print("p524 output dir exists:", (ROOT / "kaggle/p524/output").exists())

"""Build a ~2.6k-molecule mini copy of train.parquet so the REAL V11 prep/train code
can be run end-to-end on CPU in minutes.

Design (all deterministic, seed 20261207):
  * 40 molecular formulas with 60..500 measured isomers each
  * per formula: first 5 (inchikey-sorted) molecules become HELD-OUT eval anchors,
    the rest (<=90) are training molecules
  * spectra: <=3 per molecule, >=3 valid peaks (V11's own filter)
  * pool_mini.parquet lists every molecule with in_pool=1 so genuine same-formula
    decoys exist for the eval slates

Writes  mini/train_mini.parquet  mini/pool_mini.parquet  mini/manifest_mini.parquet
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
TR = ROOT / "data" / "train.parquet"
OUT = ROOT / "analysis" / "deepseek" / "r5train" / "mini"
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()

# ---------------- pass 1: molecular formula groups ----------------
mol_form: dict[str, str] = {}
mol_smi: dict[str, str] = {}
pf = pq.ParquetFile(TR)
for b in pf.iter_batches(200_000, columns=["inchikey14", "molecular_formula", "normalized_smiles"]):
    ik = b.column(0).to_pylist()
    fo = b.column(1).to_pylist()
    sm = b.column(2).to_pylist()
    for a, c, d in zip(ik, fo, sm):
        if a not in mol_form:
            mol_form[a] = str(c)
            mol_smi[a] = str(d)
    del ik, fo, sm, b
print("unique molecules", len(mol_form), round(time.time() - t0, 1), "s", flush=True)

by_form: dict[str, list[str]] = defaultdict(list)
for ik, f in mol_form.items():
    by_form[f].append(ik)

cands = [(f, sorted(v)) for f, v in by_form.items() if 60 <= len(v) <= 500]
rng = np.random.default_rng(20261207)
rng.shuffle(cands)
chosen = cands[:40]
wanted: set[str] = set()
val_set: set[str] = set()
n_per_form = []
for f, v in chosen:
    v = v[:90]
    val_set.update(v[:5])
    wanted.update(v)
    n_per_form.append(len(v))
print("formulas", len(chosen), "wanted mols", len(wanted), "val anchors", len(val_set),
      "median members/formula", int(np.median(n_per_form)), flush=True)

# ---------------- pass 2: grab spectra rows ----------------
cols = ["inchikey14", "normalized_smiles", "ingest_lib", "molecular_formula", "ionization_mode",
        "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev",
        "instrument_type", "num_peaks"]
have = defaultdict(int)
rows = []
for b in pf.iter_batches(100_000, columns=cols):
    d = b.to_pydict()
    n = len(d["inchikey14"])
    for i in range(n):
        ik = d["inchikey14"][i]
        if ik not in wanted or have[ik] >= 3:
            continue
        prec = d["precursor_mz"][i]
        mz = d["ms2_mzs"][i]
        it = d["ms2_normalized_intensities"][i]
        if prec is None or not np.isfinite(prec) or prec <= 0:
            continue
        if mz is None or it is None or len(mz) < 3 or len(mz) != len(it):
            continue
        rows.append({c: d[c][i] for c in cols})
        have[ik] += 1
    del b, d
print("spectra rows", len(rows), "mols with spectra", len(have),
      "missing", len(wanted) - len(have), round(time.time() - t0, 1), "s", flush=True)

df = pd.DataFrame(rows)
df["ingest_lib"] = [("gnps" if ik in val_set else lib) for ik, lib in zip(df["inchikey14"], df["ingest_lib"])]
df["instrument_type"] = "timsTOF"  # mini bench forces timsTOF so the eval path has spectra
df.to_parquet(OUT / "train_mini.parquet", index=False)

ik2smi = {}
for ik in wanted:
    ik2smi[ik] = mol_smi[ik]
mol_tab = pd.DataFrame({
    "key": list(wanted),
    "smiles": [ik2smi[k] for k in wanted],
    "src": np.array([2 if k in val_set else 1 for k in wanted], dtype=np.int16),
})
mol_tab.to_parquet(OUT / "pool_mini.parquet", index=False)

pd.DataFrame({
    "key": list(wanted),
    "split": ["validation" if k in val_set else "train" for k in wanted],
}).to_parquet(OUT / "manifest_mini.parquet", index=False)

(OUT / "mini_meta.json").write_text(json.dumps({
    "formulas": len(chosen),
    "molecules": len(wanted),
    "val_anchors": len(val_set),
    "spectra": len(df),
    "spectra_per_mol_mean": round(len(df) / max(1, len(have)), 2),
    "n_formula_groups": len(by_form),
}, indent=2))
print("WROTE", OUT, round(time.time() - t0, 1), "s", flush=True)

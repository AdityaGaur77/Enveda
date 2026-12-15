"""Build held-out timsTOF NP queries for R8.
Sources: 99 timnp_val_mids + 17 quarantine from timnp_cv500_meta.npz (mini).
These are in_train molecules excluded from cv_train_mask (scaffold-held-out from
best_validation checkpoints). We confirm they are timsTOF enveda-180/enp in train.parquet.
"""
import json, os, hashlib, sys
import numpy as np, pandas as pd
from pathlib import Path

R = Path(r"C:/Users/adity/Downloads/Enveda")
WORK = R / "analysis/deepseek/work"
WORK.mkdir(exist_ok=True)

# 1) held-out mols from mini meta
meta = np.load(R / "analysis/deepseek/r5train/mini/data/timnp_cv500_meta.npz", allow_pickle=True)
val = set(meta["timnp_val_mids"].tolist())
ex = meta["train_exclude_mask"]
cv = meta["cv_train_mask"]
mol = pd.read_parquet(R / "analysis/deepseek/r5train/mini/data/mol_meta.parquet")
held = mol[ex & (mol["in_train"] == 1)].copy()
held["held_reason"] = held.index.map(lambda i: "timnp_val500" if i in val else "scaffold_excluded_quarantine")
print("held out in_train mols:", len(held))
print(held["held_reason"].value_counts().to_dict())

# 2) confirm timsTOF enveda-180/enp in train.parquet and collect spectra
held_ik = set(held["ik14"].astype(str))
import pyarrow.parquet as pq
pf = pq.ParquetFile(R / "data/train.parquet")
cols = ["inchikey14","ingest_lib","instrument_type","precursor_mz","adduct","ionization_mode",
        "collision_energy_ev","ms2_mzs","ms2_normalized_intensities","normalized_smiles"]
rows = []
for rg in range(pf.metadata.num_row_groups):
    df = pf.read_row_group(rg, columns=cols).to_pandas()
    df = df[df["inchikey14"].isin(held_ik)]
    df = df[df["instrument_type"] == "timsTOF"]
    df = df[df["ingest_lib"].isin(["enveda-180","enveda-np-examples"])]
    if len(df):
        rows.append(df)
    if (rg+1) % 20 == 0:
        print(f"  rg {rg+1}/{pf.metadata.num_row_groups} kept_rows={sum(len(x) for x in rows)}")
spec = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
print("timsTOF enveda spectra for held mols:", len(spec))
print("unique mols with spectra:", spec["inchikey14"].nunique())
print("ingest_lib:", spec["ingest_lib"].value_counts().to_dict())
print("adduct:", spec["adduct"].value_counts().to_dict())

# 3) one query per molecule (canonical score key = inchikey14 as stored; also compute RDKit tautomer key)
sys.path.insert(0, str(R / "ext/ahmedberatozer__casmi26-v4b-models/code"))
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")
te = rdMolStandardize.TautomerEnumerator()

def canon_key(smi):
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None: return None, None, None
    can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    ik = Chem.MolToInchiKey(mol)[:14]
    try:
        tm = te.Canonicalize(mol)
        tk = Chem.MolToInchiKey(tm)[:14]
    except Exception:
        tk = ik
    f = rdMolDescriptors.CalcMolFormula(mol)
    m = rdMolDescriptors.CalcExactMolWt(mol)
    return can, tk, (f, m)

# pick representative spectrum set per molecule (keep up to 3 spectra like r5)
# but keep all for reference
# build query table
qrows = []
spec_rows = []
missing = []
for ik14, g in spec.groupby("inchikey14"):
    mrow = held[held["ik14"].astype(str) == ik14]
    if len(mrow) == 0:
        missing.append(ik14); continue
    mrow = mrow.iloc[0]
    smi = str(g["normalized_smiles"].iloc[0])
    can, tk, fm = canon_key(smi)
    if fm is None:
        missing.append(ik14); continue
    formula, mass = fm
    # prefer enveda-np-examples label but keep actual ingest
    libs = sorted(g["ingest_lib"].unique().tolist())
    qrows.append(dict(
        key=ik14, # use stored ik14 as key (matches mini/meta)
        smiles=can,
        formula=formula,
        exact_mass=mass,
        held_reason=str(mrow["held_reason"]),
        ingest_libs=",".join(libs),
        n_spectra=len(g),
        adducts=",".join(sorted(g["adduct"].astype(str).unique())),
        score_key_tautomer=tk,
    ))
    # store spectra (cap 3 per molecule for scoring speed, deterministic)
    gg = g.head(3)
    for _, sr in gg.iterrows():
        ce = sr["collision_energy_ev"]
        if isinstance(ce, (list, np.ndarray)):
            ce = float(ce[0]) if len(ce) else 0.0
        elif ce is None or (isinstance(ce, float) and np.isnan(ce)):
            ce = 0.0
        else:
            try: ce = float(ce)
            except Exception: ce = 0.0
        spec_rows.append(dict(
            key=ik14,
            precursor_mz=float(sr["precursor_mz"]),
            adduct=str(sr["adduct"]),
            pol=str(sr["ionization_mode"]),
            collision_energy_ev=float(ce),
            mzs=np.asarray(sr["ms2_mzs"], dtype=np.float32),
            its=np.asarray(sr["ms2_normalized_intensities"], dtype=np.float32),
        ))

q = pd.DataFrame(qrows)
sp = pd.DataFrame(spec_rows)
print("queries:", len(q), "spec rows:", len(sp))
print("held_reason:", q["held_reason"].value_counts().to_dict())
print("ingest_libs:", q["ingest_libs"].value_counts().to_dict())
print("missing:", len(missing))

# 4) COCONUT/LOTUS membership
# COCONUT: use coco_meta keys (inchikey14?) and/or the coconut parquet
coco_keys = set()
try:
    coco = pd.read_pickle(R / "ext/prvsiyan__coconut-casmi26-candidates/coco_meta.pkl")
    # keys may be inchikey14
    for k in coco["keys"].astype(str).tolist():
        coco_keys.add(k[:14])
    print("coconut keys loaded:", len(coco_keys))
except Exception as e:
    print("coconut load failed:", e)
# LOTUS: look for lotus files
lotus_keys = set()
lotus_path = R / "ext/lotus"
if lotus_path.exists():
    for fn in os.listdir(lotus_path):
        print("lotus file:", fn)
# also check yangkuangou coconut keys
try:
    p = R / "ext/yangkuangou__coconut-2026-10-casmi26-keys"
    if p.exists():
        for fn in os.listdir(p):
            print("coconut-keys file:", fn)
except Exception:
    pass

q["in_coconut"] = q["key"].isin(coco_keys)
print("in_coconut:", q["in_coconut"].sum(), "/", len(q))

# mark natural product preference: enveda-np-examples or in_coconut
q["is_np_preferred"] = q["ingest_libs"].str.contains("enveda-np-examples") | q["in_coconut"]
print("np_preferred:", q["is_np_preferred"].sum())

# 5) save
q.to_parquet(WORK / "r8_tims_queries.parquet", index=False)
sp.to_parquet(WORK / "r8_tims_spectra.parquet", index=False)
# also save the held meta
held.to_parquet(WORK / "r8_tims_held_meta.parquet", index=False)
print("saved", WORK / "r8_tims_queries.parquet")
print(q[["key","formula","mass" if False else "exact_mass","held_reason","ingest_libs","in_coconut","n_spectra"]].head().to_string())

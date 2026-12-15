"""Build the held-out external-library population (queries + spectra) for R5-deep.

Rules: extlib2 (GNPS2 + MassBank + MSnLib), [M+H]+ / [M-H]-, time-of-flight instruments
(QTOF, Q-TOF, QFT=Q-TOF, ITFT=IT-TOF, timsTOF), structure present, truth inchikey14 NOT in
data/train.parquet. One query per molecule, up to 3 spectra.
"""
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog("rdApp.*")

R = r"C:/Users/adity/Downloads/Enveda"
OUT = R + "/analysis/deepseek/work"

t = pq.read_table(R + "/data/train.parquet", columns=["inchikey14"])
train = set(pd.unique(t.column("inchikey14").to_pandas().astype(str)))

meta = pd.read_parquet(R + "/ext/extlib2/ext2_meta.parquet")
meta["row"] = np.arange(len(meta))
meta["inchikey14"] = meta.inchikey14.astype(str)
ins = meta.instrument.astype(str).str.lower()
istof = ins.str.contains("tof") | ins.str.contains("qft") | ins.str.contains("itft")
ok = istof & meta.adduct.isin(["[M+H]+", "[M-H]-"]) & (~meta.inchikey14.isin(train)) \
     & meta.normalized_smiles.notna() & (meta.inchikey14.str.len() == 14)
m = meta[ok].copy()
print("candidate spectra rows", len(m), "structures", m.inchikey14.nunique(), flush=True)

PROTON = 1.007276466621
mz_flat = np.load(R + "/ext/extlib2/ext2_mz_flat.npy")
in_flat = np.load(R + "/ext/extlib2/ext2_in_flat.npy")
offs = np.load(R + "/ext/extlib2/ext2_offsets.npy")
print("offsets", offs.shape, "flat", mz_flat.shape, flush=True)

rows = []
for r in m.itertuples(index=False):
    smi = r.normalized_smiles
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        continue
    nheavy = mol.GetNumHeavyAtoms()
    if nheavy < 6 or nheavy > 70:
        continue
    exact = float(rdMolDescriptors.CalcExactMolWt(mol))
    prec = float(r.precursor_mz)
    neut = prec - PROTON if r.adduct == "[M+H]+" else prec + PROTON
    if exact <= 0 or abs(neut - exact) / exact * 1e6 > 25.0:
        continue
    i0, i1 = int(offs[r.row]), int(offs[r.row + 1])
    mzs = mz_flat[i0:i1].astype(np.float64)
    its = in_flat[i0:i1].astype(np.float64)
    if len(mzs) < 5 or len(mzs) != len(its):
        continue
    rows.append(dict(key=r.inchikey14, smiles=smi, formula=rdMolDescriptors.CalcMolFormula(mol),
                     exact_mass=exact, neutral=neut, adduct=r.adduct, pol=r.ionization_mode,
                     instrument=r.instrument, source=r.source, n_peaks=int(len(mzs)),
                     precursor_mz=prec, mzs=mzs.tolist(), its=its.tolist()))
sp = pd.DataFrame(rows)
print("kept spectra", len(sp), "structures", sp.key.nunique(), flush=True)

# per molecule: up to 3 spectra, prefer QTOF over QFT, then peak count
sp["is_qtof"] = sp.instrument.astype(str).str.lower().str.contains("qtof|q-tof|timstof")
agg = sp.groupby("key").agg(is_qtof=("is_qtof", "max"), n_peaks=("n_peaks", "max"),
                            n_spec_all=("n_peaks", "size")).reset_index()
# target 200: all QTOF, fill with QFT by peak count
qtof_keys = set(agg[agg.is_qtof].key)
print("QTOF molecules", len(qtof_keys), "QFT-only", len(agg) - len(qtof_keys), flush=True)
rng = np.random.default_rng(7)
qft = agg[~agg.key.isin(qtof_keys)].sort_values("n_peaks", ascending=False)
need = max(0, 200 - len(qtof_keys))
chosen = list(qtof_keys) + list(qft.key.head(need))
if len(chosen) > 200:
    chosen = list(rng.choice(sorted(chosen), 200, replace=False))
print("chosen queries", len(chosen), flush=True)

sel = sp[sp.key.isin(chosen)].copy()
picks = []
for k, g in sel.groupby("key"):
    g = g.sort_values(["is_qtof", "n_peaks"], ascending=False)
    g = g.drop_duplicates("adduct")
    picks.append(g.head(3))
spq = pd.concat(picks, ignore_index=True)
print("query spectra rows", len(spq), "molecules", spq.key.nunique(), flush=True)

spq[["key", "smiles", "formula", "exact_mass", "neutral", "adduct", "pol", "instrument",
     "source", "n_peaks", "precursor_mz", "mzs", "its"]].to_parquet(OUT + "/r5_spectra.parquet")
q = spq.groupby("key").agg(smiles=("smiles", "first"), formula=("formula", "first"),
                           exact_mass=("exact_mass", "first"), neutral=("exact_mass", "first"),
                           adduct=("adduct", lambda x: ";".join(sorted(set(x)))),
                           instrument=("instrument", "first"), n_spec=("n_peaks", "size")).reset_index()
q.to_parquet(OUT + "/r5_queries.parquet")
json.dump(dict(n_queries=len(q), n_spectra=len(spq), qtof=len(qtof_keys),
               n_spec_counts=q.n_spec.value_counts().to_dict()), open(OUT + "/r5_qstats.json", "w"), indent=1)
print(q.head(3).to_string())
print("saved", len(q))

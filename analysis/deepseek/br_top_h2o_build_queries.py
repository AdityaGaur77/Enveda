"""Build the frozen BR_TOP non-example, sanpier-held-out TOF dehydration bench.

Selection uses metadata and the public split only, never candidate ranks or model scores.
Outputs work/br_top_h2o_{queries,spectra}.parquet and a selection audit.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
R = Path(r"C:/Users/adity/Downloads/Enveda")
W = R / "analysis/deepseek/work"
WATER = ["[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-"]
NATIVE = ["[M+H]+", "[M-H]-"]
SUPPORTED = WATER + NATIVE
PROTON = 1.007276466621
H2O = 18.01056468403


def is_tof(s):
    s = str(s).lower()
    return "tof" in s or "qft" in s or "itft" in s


def neutral(prec, adduct):
    if adduct == "[M+H]+":
        return prec - PROTON
    if adduct == "[M-H]-":
        return prec + PROTON
    if adduct == "[M-H2O+H]+":
        return prec + H2O - PROTON
    if adduct == "[M-2H2O+H]+":
        return prec + 2 * H2O - PROTON
    if adduct == "[M-H2O-H]-":
        return prec + H2O + PROTON
    return np.nan


# Metadata/split selection. Water rows determine eligibility; no score or candidate file is consulted.
cols = ["inchikey14", "normalized_smiles", "ingest_lib", "adduct", "instrument_type",
        "ionization_mode", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
t = pq.read_table(R / "data/train.parquet", columns=cols,
                  filters=[("adduct", "in", SUPPORTED)]).to_pandas()
man = pd.read_parquet(R / "ext/sanpier__casmi-spectrum-model-v1/spectrum_split_manifest.parquet",
                      columns=["key", "split"])
val = set(man.key[man.split == "validation"].astype(str))
t["tof"] = t.instrument_type.map(is_tof)
# Non-example means molecule-level exclusion, not merely dropping the example rows: a query
# with an enveda-np-examples spectrum under any supported adduct is ineligible.
example_keys = set(t.inchikey14[t.ingest_lib == "enveda-np-examples"].astype(str))
water = t[t.adduct.isin(WATER) & t.tof & (~t.inchikey14.astype(str).isin(example_keys)) &
          t.inchikey14.astype(str).isin(val)]
keys = sorted(water.inchikey14.astype(str).unique())
assert len(keys) > 200, len(keys)

# Include native ion forms only when acquired on a TOF-family instrument for the same held-out molecule.
d = t[t.inchikey14.astype(str).isin(keys) & t.tof & t.adduct.isin(SUPPORTED) &
      (~t.inchikey14.astype(str).isin(example_keys))].copy()
d["key"] = d.inchikey14.astype(str)
d["n_peaks"] = d.ms2_mzs.map(len)
d = d[(d.n_peaks >= 5) & d.normalized_smiles.notna() & d.precursor_mz.notna()]

qrows, srows, dropped = [], [], {}
for key in keys:
    g0 = d[d.key == key]
    if not len(g0) or not g0.adduct.isin(WATER).any():
        dropped[key] = "no_valid_water_row"
        continue
    smi = str(g0.normalized_smiles.iloc[0])
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        dropped[key] = "smiles_parse"
        continue
    formula = rdMolDescriptors.CalcMolFormula(mol)
    exact = float(rdMolDescriptors.CalcExactMolWt(mol))
    valid = []
    for row in g0.itertuples(index=False):
        nm = neutral(float(row.precursor_mz), str(row.adduct))
        ppm = abs(nm - exact) / exact * 1e6
        if np.isfinite(ppm) and ppm <= 25.0:
            valid.append((row, nm, ppm))
    if not any(str(x[0].adduct) in WATER for x in valid):
        dropped[key] = "mass_inconsistent_water"
        continue
    # One representative per adduct first, dehydration before native; fill to three by peak count.
    valid.sort(key=lambda x: (0 if str(x[0].adduct) in WATER else 1,
                              WATER.index(str(x[0].adduct)) if str(x[0].adduct) in WATER else NATIVE.index(str(x[0].adduct)),
                              -int(x[0].n_peaks), str(x[0].spectrum_id) if hasattr(x[0], "spectrum_id") else ""))
    picked, seen = [], set()
    for item in valid:
        ad = str(item[0].adduct)
        if ad not in seen:
            picked.append(item)
            seen.add(ad)
        if len(picked) == 3:
            break
    picked_ids = {id(item) for item in picked}
    if len(picked) < 3:
        for item in valid:
            if id(item) not in picked_ids:
                picked.append(item)
                picked_ids.add(id(item))
            if len(picked) == 3:
                break
    water_ads = sorted({str(x[0].adduct) for x in valid if str(x[0].adduct) in WATER})
    qrows.append(dict(key=key, smiles=Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
                      formula=formula, exact_mass=exact, adduct=";".join(water_ads),
                      instrument=";".join(sorted({str(x[0].instrument_type) for x in valid})),
                      ingest_libs=";".join(sorted({str(x[0].ingest_lib) for x in valid})),
                      n_spec=len(picked), n_water_rows=int(sum(str(x[0].adduct) in WATER for x in valid)),
                      has_single=("[M-H2O+H]+" in water_ads or "[M-H2O-H]-" in water_ads),
                      has_double=("[M-2H2O+H]+" in water_ads)))
    for row, nm, ppm in picked:
        ce = row.collision_energy_ev
        if isinstance(ce, (list, np.ndarray)):
            ce = float(np.mean(np.asarray(ce, float))) if len(ce) else 0.0
        try:
            ce = float(ce) if ce is not None and np.isfinite(float(ce)) else 0.0
        except Exception:
            ce = 0.0
        srows.append(dict(key=key, precursor_mz=float(row.precursor_mz), adduct=str(row.adduct),
                          pol=str(row.ionization_mode), collision_energy_ev=ce,
                          mzs=np.asarray(row.ms2_mzs, dtype=np.float32),
                          its=np.asarray(row.ms2_normalized_intensities, dtype=np.float32),
                          neutral=nm, mass_ppm=ppm))

q = pd.DataFrame(qrows)
sp = pd.DataFrame(srows)
q.to_parquet(W / "br_top_h2o_queries.parquet", index=False)
sp.to_parquet(W / "br_top_h2o_spectra.parquet", index=False)
audit = dict(n_selected=len(q), n_spectra=len(sp), dropped=dropped,
             adduct_molecules=q.assign(a=q.adduct.str.split(";")).explode("a").a.value_counts().to_dict(),
             libraries=q.assign(a=q.ingest_libs.str.split(";")).explode("a").a.value_counts().to_dict(),
             has_single=int(q.has_single.sum()), has_double=int(q.has_double.sum()),
             split="sanpier validation only; every molecule appearing in enveda-np-examples excluded; TOF instruments only",
             selection_seed=None)
json.dump(audit, open(W / "br_top_h2o_selection.json", "w"), indent=1)
print(json.dumps(audit, indent=1))
print(q.head(5).to_string(index=False))

"""enveda-np-examples (same pipeline as the hidden test) as leak-free queries for best_validation V-models.
Eligible = jnliang TimNP-CV-500 rule (has timsTOF spectra, Murcko scaffold non-empty with <=200 train molecules);
all eligible np-example scaffolds were held out of CV training. Pools = all COCONUT-2026 same-formula structures (+truth).
"""
import numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Descriptors import ExactMolWt
RDLogger.DisableLog("rdApp.*")
W = "analysis/deepseek/work/"
mol = pq.read_table("data/train.parquet", columns=["inchikey14", "normalized_smiles"]).to_pandas().drop_duplicates("inchikey14")
def scaf(s):
    m = Chem.MolFromSmiles(s)
    if m is None: return "NOSCAF"
    try: sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    except Exception: return "NOSCAF"
    return sc or "NOSCAF"
mol["scaf"] = [scaf(s) for s in mol.normalized_smiles]
cnt = mol.scaf.value_counts()
sp = pq.read_table("data/train.parquet", filters=[("ingest_lib", "=", "enveda-np-examples")]).to_pandas()
sp = sp[sp.instrument_type == "timsTOF"]
keys = sp.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles", "molecular_formula"]]
keys["scaf"] = [scaf(s) for s in keys.normalized_smiles]
keys["n_scaf"] = keys.scaf.map(cnt).fillna(0)
el = keys[(keys.scaf != "NOSCAF") & (keys.n_scaf <= 200)].copy()
print("np-examples timsTOF", len(keys), "eligible (held out)", len(el))
el["exact_mass"] = [ExactMolWt(Chem.MolFromSmiles(s)) for s in el.normalized_smiles]
q = pd.DataFrame(dict(key=el.inchikey14, smiles=el.normalized_smiles, formula=el.molecular_formula, exact_mass=el.exact_mass,
                      neutral=el.exact_mass, adduct="", instrument="timsTOF", n_spec=0))
s = sp[sp.inchikey14.isin(set(q.key))]
spec = pd.DataFrame(dict(key=s.inchikey14, smiles=s.normalized_smiles, formula=s.molecular_formula, exact_mass=0.0, neutral=0.0,
                         adduct=s.adduct, pol=s.ionization_mode, instrument=s.instrument_type, source="enveda-np-examples",
                         n_peaks=s.num_peaks, precursor_mz=s.precursor_mz, mzs=s.ms2_mzs, its=s.ms2_normalized_intensities,
                         collision_energy_ev=s.collision_energy_ev))
spec.to_parquet(W + "web1208_np_spectra.parquet"); q.to_parquet(W + "web1208_np_q.parquet")
c = pd.read_parquet("ext/yangkuangou__coconut-2026-10-casmi26-keys/coconut_casmi26_keys.parquet",
                    columns=["official_key14", "smiles", "exact_mass"]).drop_duplicates("official_key14").sort_values("exact_mass")
cm = c.exact_mass.values; rows = []
for r in q.itertuples():
    a, b = np.searchsorted(cm, [r.exact_mass * (1 - 5e-6), r.exact_mass * (1 + 5e-6)])
    rows.append((r.key, r.key, r.smiles))
    for k, sm in zip(c.official_key14.values[a:b], c.smiles.values[a:b]):
        m = Chem.MolFromSmiles(sm)
        if k != r.key and m is not None and CalcMolFormula(m) == r.formula: rows.append((r.key, k, sm))
d = pd.DataFrame(rows, columns=["qk", "skey", "smiles"])
print("cands", len(d), d.groupby("qk").size().describe().round(1).to_dict())
d.to_parquet(W + "web1208_np_cands.parquet")

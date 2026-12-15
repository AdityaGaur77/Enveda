"""Probe: formula group sizes in the pools for a few held-out queries; time keys/formulas."""
import sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")
R = r"C:/Users/adity/Downloads/Enveda"

t = pq.read_table(R + "/data/train.parquet", columns=["inchikey14"])
train = set(pd.unique(t.column("inchikey14").to_pandas().astype(str)))
meta = pd.read_parquet(R + "/ext/extlib2/ext2_meta.parquet")
meta["inchikey14"] = meta.inchikey14.astype(str)
ins = meta.instrument.astype(str).str.lower()
pat = ins.str.contains("tof") | ins.str.contains("qft") | ins.str.contains("itft")
ok = pat & meta.adduct.isin(["[M+H]+", "[M-H]-"]) & (~meta.inchikey14.isin(train)) & meta.normalized_smiles.notna()
m = meta[ok].drop_duplicates("inchikey14")
print("queries", len(m))

pool = pd.read_parquet(R + "/ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet",
                       columns=["key", "smiles", "formula"])
grp = pool.groupby("formula").size()
print("pool formulas", len(grp), "median group", grp.median(), "p90", grp.quantile(.9), "max", grp.max())

PC = R + "/ext/ahmedberatozer__casmi26-pubchem-tier"
mass = np.load(PC + "/pc_mass.npy", mmap_mode="r")
off = np.load(PC + "/pc_off.npy", mmap_mode="r")
buf = np.load(PC + "/pc_smiles.npy", mmap_mode="r")

def window(target, ppm=10.0):
    tol = target * ppm * 1e-6
    lo = int(np.searchsorted(mass, target - tol, "left")); hi = int(np.searchsorted(mass, target + tol, "right"))
    o = np.asarray(off[lo:hi + 1], np.int64); raw = bytes(buf[o[0]:o[-1]]); base = o[0]
    return [raw[o[i]-base:o[i+1]-base].decode("ascii", "ignore") for i in range(hi - lo)]

te = rdMolStandardize.TautomerEnumerator()
rng = np.random.default_rng(1)
sel = m.sample(6, random_state=3)
for r in sel.itertuples(index=False):
    smi = r.normalized_smiles
    mol = Chem.MolFromSmiles(smi)
    if mol is None: continue
    f = rdMolDescriptors.CalcMolFormula(mol)
    exact = rdMolDescriptors.CalcExactMolWt(mol)
    # neutral mass from precursor
    print("\n--", r.inchikey14, f, round(exact, 4), r.adduct, r.instrument)
    print("   pool group:", int(grp.get(f, 0)))
    t0 = time.time(); ws = window(exact); t1 = time.time()
    t2 = time.time()
    keep = []
    for s in ws:
        mm = Chem.MolFromSmiles(s)
        if mm is not None and rdMolDescriptors.CalcMolFormula(mm) == f:
            keep.append(s)
    t3 = time.time()
    print("   window rows %d (%.2fs)  same-formula %d  formula time %.2fs" % (len(ws), t1-t0, len(keep), t3-t2))
    t4 = time.time()
    for s in keep[:200]:
        k = te.Canonicalize(Chem.MolFromSmiles(s))
        Chem.MolToInchiKey(k)
    print("   score_key ~ %.1f ms/cand" % ((time.time()-t4)/max(len(keep[:200]),1)*1000))

"""Build leak-clean external bench from extlib2 (GNPS2 + MassBank + MSnLib).

Query molecules: inchikey14 with >=2 spectra, adduct in {[M+H]+, [M-H]-}, and
inchikey14 NOT in data/train.parquet.  Candidates per molecule: truth +
same-formula decoys sampled from extlib2 structures.

Writes analysis/deepseek/r6_agg/bench_ext.parquet
"""
import json, os, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog("rdApp.*")

ROOT = r"C:\Users\adity\Downloads\Enveda"
OUT = os.path.join(ROOT, "analysis", "deepseek", "r6_agg")
os.makedirs(OUT, exist_ok=True)
N_MOL = int(os.environ.get("AG_NMOL", "90"))
MAX_SPEC = 4
MAX_DECOY = 24

t0 = time.time()
meta_all = pd.read_parquet(os.path.join(ROOT, "ext/extlib2/ext2_meta.parquet"))
meta_all["rowid"] = np.arange(len(meta_all))
meta_all["key"] = meta_all.inchikey14.astype(str)
meta = meta_all[meta_all.adduct.isin(["[M+H]+", "[M-H]-"]) & meta_all.inchikey14.notna()].reset_index(drop=True)
print("scorable rows", len(meta), round(time.time() - t0, 1), flush=True)

trk = set(str(x) for x in pq.read_table(os.path.join(ROOT, "data/train.parquet"),
                                        columns=["inchikey14"]).column("inchikey14").to_pylist())
meta = meta[~meta.key.isin(trk)]
print("leak-clean rows", len(meta), "keys", meta.key.nunique(), round(time.time() - t0, 1), flush=True)

sz = meta.groupby("key").size()
sz = sz[sz >= 2]
rng = np.random.default_rng(7)
take = rng.choice(np.array(sz.index), size=min(N_MOL, len(sz)), replace=False)
print("sampled", len(take), "from", len(sz), round(time.time() - t0, 1), flush=True)

offs = np.load(os.path.join(ROOT, "ext/extlib2/ext2_offsets.npy"))
mz = np.load(os.path.join(ROOT, "ext/extlib2/ext2_mz_flat.npy"))
it = np.load(os.path.join(ROOT, "ext/extlib2/ext2_in_flat.npy"))

uniq = meta_all[["key", "normalized_smiles"]].drop_duplicates("key")
forms, keysmi = {}, {}
for k, s in zip(uniq.key, uniq.normalized_smiles):
    s = str(s)
    m = Chem.MolFromSmiles(s)
    forms[k] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
    keysmi[k] = s
f2k = {}
for k, f in forms.items():
    if f:
        f2k.setdefault(f, []).append(k)
print("formulas", len(f2k), "structs", len(forms), round(time.time() - t0, 1), flush=True)

# mass-window decoy index (mirrors deployed mass-filtered candidate pools)
km = meta_all[["key", "exact_mass"]].dropna().drop_duplicates("key")
km = km[np.isfinite(km.exact_mass.astype(float))].sort_values("exact_mass")
kmass = km.exact_mass.to_numpy(np.float64)
kkeys = km.key.to_numpy()
print("mass index", len(kmass), round(time.time() - t0, 1), flush=True)

rows = []
for k in take:
    sub = meta[meta.key == k]
    if len(sub) > MAX_SPEC:
        sub = sub.sample(MAX_SPEC, random_state=int(rng.integers(1 << 30)))
    specs = []
    for r in sub.itertuples(index=False):
        a, b = int(offs[int(r.rowid)]), int(offs[int(r.rowid) + 1])
        mm = mz[a:b].astype(np.float64); ww = it[a:b].astype(np.float64)
        ok = (mm > 0) & (ww > 0) & np.isfinite(mm) & np.isfinite(ww)
        mm, ww = mm[ok], ww[ok]
        if len(mm) < 3:
            continue
        ww = ww / max(float(ww.max()), 1e-9)
        specs.append({"mz": [round(float(x), 5) for x in mm.tolist()],
                      "it": [round(float(x), 6) for x in ww.tolist()],
                      "prec": float(r.precursor_mz), "adduct": str(r.adduct),
                      "mode": str(r.ionization_mode), "instrument": str(r.instrument)})
    f = forms.get(k)
    if len(specs) < 2 or not f:
        continue
    m = float(sub.exact_mass.iloc[0])
    others = []
    for rel in (5e-6, 1e-5, 3e-5, 1e-4):
        tol = max(m * rel, 0.003)
        lo = int(np.searchsorted(kmass, m - tol)); hi = int(np.searchsorted(kmass, m + tol))
        others = [x for x in kkeys[lo:hi].tolist() if x != k]
        if len(others) >= MAX_DECOY:
            break
    rng.shuffle(others)
    # top up with same-formula structures if still short
    if len(others) < 8:
        others += [x for x in f2k.get(f, []) if x != k and x not in set(others)]
    cands = [{"key": k, "smiles": keysmi[k], "truth": True}]
    cands += [{"key": c, "smiles": keysmi[c], "truth": False} for c in others[:MAX_DECOY]]
    rows.append({"key": k, "formula": f, "n_spec": len(specs),
                 "spectra": json.dumps(specs), "cands": json.dumps(cands)})

df = pd.DataFrame(rows)
df.to_parquet(os.path.join(OUT, "bench_ext.parquet"), index=False)
nc = df.cands.map(lambda s: len(json.loads(s)))
print("BENCH", len(df), "mean_spec", round(df.n_spec.mean(), 2),
      "mean_cands", round(nc.mean(), 1), "cand-spectra", int((df.n_spec * nc).sum()),
      round(time.time() - t0, 1), flush=True)
print("polars", df.n_spec.value_counts().to_dict())

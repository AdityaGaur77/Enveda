"""Presence (exact-copy version): is the visible-test compound's own structure a tier row?

Step 1: single streaming pass over `data/train.parquet`; for every `data/test.parquet` spectrum find
the train row with the same precursor (1e-4), same adduct and an identical m/z array (the copy
established in work/testq_copy.txt). That gives one structure per test molecule.
Step 2: InChIKey-14 of that structure vs `pc_ik14[lo:hi]` of the +/-10 ppm window (aligned 1:1 with
`pc_mass.npy`). A hit means the deployed analogue vote scores the true row 1.0*1.0 -> tier rank 1.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import analog_bench as ab

ab._init()
IK = ab._W["ik"]

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

te = pd.read_parquet(ROOT / "data/test.parquet")
spec = [(str(r.molecule_id), float(r.precursor_mz), str(r.adduct), np.asarray(r.ms2_mzs, float))
        for r in te.itertuples(index=False)]
print("test spectra", len(spec), "molecules", len({s[0] for s in spec}), flush=True)

prec = np.array([s[1] for s in spec])
order = np.argsort(prec, kind="stable")
psort = prec[order]

found = {}
pf = pq.ParquetFile(ROOT / "data/train.parquet")
cols = ["normalized_smiles", "adduct", "precursor_mz", "ms2_mzs"]
nbatch = 0
for batch in pf.iter_batches(batch_size=50_000, columns=cols):
    nbatch += 1
    d = batch.to_pydict()
    tp = np.asarray(d["precursor_mz"], float)
    lo = np.searchsorted(psort, tp - 1e-4, "left")
    hi = np.searchsorted(psort, tp + 1e-4, "right")
    cand = np.flatnonzero(hi > lo)
    if not cand.size:
        continue
    ad = d["adduct"]
    sm = d["normalized_smiles"]
    mz = d["ms2_mzs"]
    for i in cand:
        for j in order[lo[i]:hi[i]]:
            mid = spec[j][0]
            if mid in found or ad[i] != spec[j][2]:
                continue
            a = np.asarray(mz[i], float)
            b = spec[j][3]
            if a.size == b.size and a.size and np.allclose(a, b):
                found[mid] = sm[i]
    if nbatch % 10 == 0:
        print("batch", nbatch, "copies", len(found), flush=True)

print("exact-copy structures", len(found), "/", len({s[0] for s in spec}), flush=True)


def ik14(smi):
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    return Chem.MolToInchiKey(m).split("-")[0]


rows = []
for mid, smi in found.items():
    prec_mz, adduct = next((s[1], s[2]) for s in spec if s[0] == mid)
    neutral = prec_mz + (-1.00728 if adduct.endswith("+") else 1.00728)
    target = ik14(smi)
    lo, hi, _ = ab._window(neutral)
    n = max(0, hi - lo)
    sl = np.asarray(IK[lo:hi]) if n else np.array([], dtype="S14")
    n_present = int((sl == target.encode()).sum()) if target else 0
    rows.append(dict(mid=mid, present=int(n_present > 0), n_present=n_present, rows=n,
                     target=target or "", adduct=adduct))

d = pd.DataFrame(rows).sort_values(["present", "n_present"])
d.to_parquet(WORK / "analog_testq_presence.parquet", index=False)
print("molecules with an exact copy:", len(d))
print("tier rows: median %d min %d max %d" % (d.rows.median(), d.rows.min(), d.rows.max()))
print("own structure present in tier: %d / %d = %.3f"
      % (int((d.present > 0).sum()), len(d), float((d.present > 0).mean())))
print("rows with the same InChIKey-14:",
      d.n_present.describe()[["min", "50%", "max"]].to_dict())
print("by adduct:", d.groupby("adduct").present.agg(["size", "mean"]).to_dict())

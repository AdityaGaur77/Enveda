"""Re-print just the pure-swap block, untruncated, for the report numbers."""
import hashlib
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"


def half(mid):
    return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"


frames = [pd.read_parquet(f"{ROOT}/work/out_v69-fair{k}/rank_rows.parquet") for k in range(3)]
df = pd.concat(frames, ignore_index=True)
df = df[df.sub_rank <= 25].copy()
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fp = {s: (gen.GetFingerprint(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) is not None else None)
      for s in df.smiles.unique()}

recs = []
for mid, g in df.groupby("mid"):
    g = g.sort_values("sub_rank")
    smis = g.smiles.tolist()
    fps = [fp[s] for s in smis]
    n = len(smis)
    cent = np.full(n, np.nan)
    for i in range(n):
        if fps[i] is None:
            continue
        sims = np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps))
        m = np.ones(n, bool); m[i] = False
        v = sims[m]; v = v[~np.isnan(v)]
        cent[i] = v.mean() if len(v) else np.nan
    for i, r in enumerate(g.itertuples()):
        recs.append(dict(mid=mid, half=half(mid), rk=int(r.sub_rank),
                         is_t=int(r.is_truth), cent=cent[i]))
R = pd.DataFrame(recs).dropna(subset=["cent"]).reset_index(drop=True)
mols = [g for _, g in R.groupby("mid")]
fit = [g for g in mols if g.half.iloc[0] == "fit"]
test = [g for g in mols if g.half.iloc[0] == "test"]
print(f"fit {len(fit)}  test {len(test)}  total {len(mols)}")


def swap_d(g, margin):
    r1 = g[g.rk == 1]; r2 = g[g.rk == 2]; t = g[g.is_t == 1]
    if len(r1) == 0 or len(r2) == 0 or len(t) == 0:
        return 0.0, False
    if not ((float(r2.cent.iloc[0]) - float(r1.cent.iloc[0])) > margin):
        return 0.0, False
    tr = int(t.rk.iloc[0])
    return (0.5 if tr == 2 else -0.5 if tr == 1 else 0.0), True


for m in [0.0, 0.01, 0.02, 0.03, 0.05, 0.08]:
    row = []
    for name, sel in (("fit", fit), ("test", test)):
        d = np.array([swap_d(g, m)[0] for g in sel])
        nf = sum(swap_d(g, m)[1] for g in sel)
        rng = np.random.default_rng(0)
        boots = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
        row.append(f"{name} d={d.mean():+.5f} CI[{np.percentile(boots,2.5):+.4f},{np.percentile(boots,97.5):+.4f}] fires={nf}")
    print(f"margin {m:4.2f}: " + "   ".join(row))

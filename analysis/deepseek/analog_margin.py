"""How sparse is the analog score inside the tier window, and how sharp is the 5-slot cut?

For 12 molecules: number of distinct keys with a meaningful analog score, the truth's score vs the
5th and 6th best distinct key (the merge boundary), and the score gap across that boundary.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")
import analog_bench as ab

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
ab._init()

pop = pd.read_parquet(W / "big_depth_population.parquet").set_index("key")
nb = pd.read_parquet(W / "analog_neighbors.parquet")
ana = {}
for r in nb.itertuples(index=False):
    ana.setdefault(str(r.key), []).append((str(r.smiles), float(r.modcos)))
res = pd.DataFrame(json.loads((W / "analog_bench.json").read_text())["rows"]).set_index("key")

# a spread across the outcome: analog solved, borderline, failed
keys = (res[res.rank_amax_k5 <= 1].index[:4].tolist()
        + res[(res.rank_amax_k5 > 1) & (res.rank_amax_k5 <= 5)].index[:4].tolist()
        + res[res.rank_amax_k5 > 20].index[:4].tolist())

Chem, gen = ab._W["Chem"], ab._W["gen"]
rows = []
for key in keys:
    mass = float(pop.loc[key, "mass"])
    lo, hi, smis = ab._window(mass)
    ik = ab._W["ik"]
    wkeys = [ik[lo + i].decode("ascii", "ignore") for i in range(len(smis))]
    E = np.zeros((len(smis), 2048), np.float32)
    ok = np.zeros(len(smis), bool)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        E[i] = gen.GetFingerprintAsNumPy(m)
        ok[i] = True
    A = []
    sv = []
    for smi, sc in ana[key]:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        A.append(gen.GetFingerprintAsNumPy(m))
        sv.append(max(0.0, sc))
    A = np.stack(A).astype(np.float32)
    sv = np.asarray(sv)
    order = np.argsort(-sv)[:5]
    A5, sv5 = A[order], sv[order]
    ix = np.where(ok)[0]
    inter = E[ix] @ A5.T
    T = inter / (E[ix].sum(1)[:, None] + A5.sum(1)[None, :] - inter + 1e-9)
    amax = (T * sv5[None, :]).max(1)
    # best per distinct key
    best = {}
    for j, i in enumerate(ix):
        k = wkeys[i]
        if k not in best or amax[j] > best[k]:
            best[k] = float(amax[j])
    vals = np.array(sorted(best.values(), reverse=True))
    ti = wkeys.index(key)
    truth = best[key]
    pos = int((vals > truth).sum()) + 1
    rows.append(dict(key=key, n_rows=len(smis), n_keys=len(best),
                     nonzero=int((vals > 1e-6).sum()), gt01=int((vals > 0.1).sum()),
                     gt03=int((vals > 0.3).sum()), truth=round(truth, 3), rank=pos,
                     s5=round(float(vals[4]), 3) if len(vals) > 4 else None,
                     s6=round(float(vals[5]), 3) if len(vals) > 5 else None,
                     gap5=round(float(vals[3] - vals[4]), 4) if len(vals) > 4 else None))
    print(key, rows[-1], flush=True)

d = pd.DataFrame(rows)
print("\nnonzero-score keys per window:", d.nonzero.describe()[["min", "50%", "max"]].to_dict())
print("keys with score > 0.3:", d.gt03.describe()[["min", "50%", "max"]].to_dict())
print("score at rank 5 vs 6:", d[["s5", "s6", "gap5"]].to_string(index=False))

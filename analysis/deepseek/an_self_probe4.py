"""Probe 4: can a cheap gate identify a correct base rank-1?

Signals available at test time: the base-list margin (gap_z), the top-1 model score z, and the
agreement between the base rank-1 structure and the query's own train anchors (the analogue channel
the notebook already computes).  Reports precision of each gate for the base rank-1 label.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

sys.path.insert(0, str(Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")))
RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
SELF = WORK / "an_self"
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return GEN.GetFingerprintAsNumPy(m)


def tan(a, b):
    if a is None or b is None:
        return np.nan
    i = float(a @ b)
    return i / (a.sum() + b.sum() - i + 1e-9)


good = pd.read_parquet(SELF / "base_top1.parquet").set_index("key")
meta = pd.read_parquet(SELF / "stage1_meta.parquet").set_index("key")
nb = pd.read_parquet(WORK / "analog_var_neighbors_2ad.parquet")
pairs = pd.read_parquet(SELF / "pairs.parquet")
deg = pd.concat([pairs[pairs.cos >= 0.6].a, pairs[pairs.cos >= 0.6].b]).value_counts()

tr = {}
for r in nb.itertuples(index=False):
    tr.setdefault(str(r.key), []).append((str(r.smiles), float(r.modcos)))

rows = []
for k in meta.index:
    a = [fp(s) for s, w in tr.get(k, [])]
    fa = fp(meta.loc[k, "top1_smiles"])
    agree = max([tan(fa, x) for x in a], default=np.nan)
    # also: is the top-1 structure inside the +/-10 ppm window of the benchmark truth at all (trivial)
    rows.append(dict(key=k, gap_z=meta.loc[k, "gap_z"], z1=meta.loc[k, "z1"],
                     exact=good.loc[k, "exact"], tan_to_truth=good.loc[k, "tan"],
                     n_anchor=len(a), agree=agree, degree=deg.get(k, 0)))
d = pd.DataFrame(rows)
print("n", len(d), "exact", d.exact.sum())
print("\nanchor agreement (Tanimoto of base rank-1 to the query's nearest train anchor):")
print(d.agree.quantile([0, .25, .5, .75, .9, 1]).round(3).to_dict())
for tau in (0.3, 0.4, 0.5, 0.6, 0.7):
    k = d[d.agree >= tau]
    if len(k):
        print("  agree>=%.1f  n=%2d  exact=%d  precision=%.2f  (of exact labels, tan to own truth med %.2f)"
              % (tau, len(k), k.exact.sum(), k.exact.mean(), k.tan_to_truth.median()))
print("\nrank-1 exact per spectral degree:")
print(d.groupby(d.degree.clip(0, 3)).agg(n=("key", "size"), exact=("exact", "sum")).to_string())
print("\nagreement vs exact on the 10 top-gap queries:")
t = d[d.gap_z >= d.gap_z.quantile(0.9)].sort_values("agree", ascending=False)
print(t[["gap_z", "agree", "exact", "tan_to_truth", "degree", "n_anchor"]].round(3).to_string())
d.to_parquet(SELF / "gate_probe.parquet", index=False)

"""Probe 3: base rank-1 identity/quality and gate statistics on the cached stage-1 pass."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

sys.path.insert(0, str(Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")))
import analog_bench as ab
import an_cold_leak as leak   # metric_identity / canon_ik14 / parent_ik14

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
RDLogger.DisableLog("rdApp.*")

meta = pd.read_parquet(WORK / "an_self" / "stage1_meta.parquet")
print("queries", len(meta), "with top1 smiles", meta.top1_smiles.notna().sum())
print(meta[["gap_z", "z1"]].describe().round(3).to_string())
print("\nrank_model:", meta.rank_model.notna().sum(), "in base25;",
      "truth in base top25:", int((meta.rank_model == meta.rank_model).sum()))

keys = pd.read_parquet(ROOT / "work/siteloc/keys.parquet")
ksmi = dict(zip(keys.key.astype(str), keys.smiles.astype(str)))
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return gen.GetFingerprintAsNumPy(m)


rows = []
for r in meta.itertuples(index=False):
    tsmi = ksmi.get(str(r.key))
    t_id = leak.metric_identity(tsmi) if tsmi else None
    l_id = leak.metric_identity(r.top1_smiles)
    fa, fb = fp(tsmi), fp(r.top1_smiles)
    tan = float(fa @ fb) / (fa.sum() + fb.sum() - fa @ fb + 1e-9) if fa is not None and fb is not None else np.nan
    rows.append(dict(key=r.key, gap_z=r.gap_z, z1=r.z1, rank_model=r.rank_model,
                     exact=int(bool(t_id is not None and l_id == t_id)),
                     canon=int(bool(tsmi and leak.canon_ik14(r.top1_smiles) == leak.canon_ik14(tsmi))),
                     tan=tan, top1=r.top1_smiles))
d = pd.DataFrame(rows)
print("\nbase rank-1 exact (metric id):", d.exact.sum(), "/", len(d),
      " canon:", d.canon.sum())
print("top1-label Tanimoto to truth:", d.tan.quantile([0, .25, .5, .75, 1]).round(3).to_dict())
print("Tanimoto >=0.4:", int((d.tan >= 0.4).sum()), ">=0.5:", int((d.tan >= 0.5).sum()))

print("\nby gap_z decile:")
d["dec"] = pd.qcut(d.gap_z, 10, labels=False, duplicates="drop")
print(d.groupby("dec").agg(n=("key", "size"), gap_lo=("gap_z", "min"), gap_hi=("gap_z", "max"),
                           exact=("exact", "sum"), tan50=("tan", lambda s: int((s >= 0.5).sum())),
                           tan_med=("tan", "median")).round(3).to_string())

for q in (10, 20, 30, 50):
    thr = d.gap_z.quantile(1 - q / 100)
    k = d[d.gap_z >= thr]
    print(f"top {q}% gap>= {thr:.3f}: n={len(k)} exact={k.exact.sum()} tan>=0.4={int((k.tan>=0.4).sum())} "
          f"tan_med={k.tan.median():.3f}")
d.to_parquet(WORK / "an_self" / "base_top1.parquet", index=False)

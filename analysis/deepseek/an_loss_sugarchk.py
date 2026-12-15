"""Robustness: does a looser sugar SMARTS change the prevalence conclusions?"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis/deepseek"))

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

P = {
    "sugar6_strict": "[#6,#7,#8,#16]-[CX4;H1]1[OX2][CX4][CX4][CX4][CX4]1",
    "sugar6_loose":  "[CX4]1[OX2][CX4][CX4][CX4][CX4]1",   # any pyranose ring
    "sugar5_loose":  "[CX4]1[OX2][CX4][CX4][CX4]1",        # any furanose ring
    "glycoO_loose":  "[OX2][CX4]1[OX2][CX4][CX4][CX4][CX4]1",  # O-bridge at pyranose, no H req
    "anyc_oh_lactone": "[CX3](=O)[OX2][CX4]1[OX2]",        # lactone/glycurone variants
}
pat = {k: Chem.MolFromSmarts(v) for k, v in P.items()}
print({k: p is not None for k, p in pat.items()})
pat = {k: p for k, p in pat.items() if p is not None}

# bench truths
mol = pd.read_parquet(ROOT / "ext/sanpier__casmi-spectrum-model-v1/molecules.parquet",
                      columns=["key", "smiles"])
pop = pd.read_parquet(ROOT / "analysis/deepseek/work/big_depth_population.parquet")
j = pop.merge(mol, left_on="sanpier_key", right_on="key", how="left", suffixes=("", "_m"))
cnt = {k: 0 for k in P}
for r in j.itertuples(index=False):
    m = Chem.MolFromSmiles(str(r.smiles))
    Chem.RemoveStereochemistry(m)
    for k, p in pat.items():
        if m.HasSubstructMatch(p):
            cnt[k] += 1
print("bench truths (n=100):", cnt)

# train sample (first 12k unique timsTOF molecules, batched)
import pyarrow.parquet as pq
pf = pq.ParquetFile(ROOT / "data/train.parquet")
seen = {}
for batch in pf.iter_batches(batch_size=100_000,
                             columns=["inchikey14", "normalized_smiles", "instrument_type"]):
    d = batch.to_pandas()
    d = d[d.instrument_type.astype(str).str.contains("tims", case=False)]
    for ik, smi in zip(d.inchikey14.astype(str), d.normalized_smiles):
        if ik not in seen:
            seen[ik] = smi
    if len(seen) >= 12_000:
        break
cnt = {k: 0 for k in pat}
for smi in seen.values():
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        continue
    Chem.RemoveStereochemistry(m)
    for k, p in pat.items():
        if m.HasSubstructMatch(p):
            cnt[k] += 1
print(f"train sample ({len(seen)}):", {k: f"{v} ({v/len(seen):.2%})" for k, v in cnt.items()})

"""Same-formula group structure of ranks 1-25 on our REAL submission lists (which group sizes exist)."""
import csv
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
CAND = [
    "work/out_v62-sim0_v1/submission.csv",
    "work/sub_casmi26-v54-check/submission.csv",
    "work/sub_casmi26-v52-frag10/submission.csv",
    "work/klogs/casmi26-nn480-v2np/submission.csv",
    "analysis/deepseek/work/tta_cell_harness/commit/submission.csv",
    "analysis/negmode/work/submission.csv",
]


def load(p):
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in df.columns else df.columns[-1]
    return df, col


def stats(p):
    df, col = load(p)
    sizes = Counter()
    n2_rank12 = 0
    n_mol_group = 0
    n_rows = 0
    immovable = 0
    big_r1_group = 0
    for raw in df[col]:
        sep = ";" if ";" in raw else " "
        cands = [s for s in raw.split(sep) if s][:25]
        if len(cands) < 2:
            continue
        n_rows += 1
        fms = []
        for s in cands:
            m = Chem.MolFromSmiles(s)
            fms.append(rdMolDescriptors.CalcMolFormula(m) if m is not None else "")
        g = Counter(fms)
        for f, c in g.items():
            if c >= 2:
                sizes[c] += 1
        if len(g) < len(fms):
            n_mol_group += 1
        if len(fms) >= 2 and fms[0] == fms[1]:
            n2_rank12 += 1
            if g[fms[0]] == 2:
                immovable += 1          # the rank1/rank2 pair IS the whole formula group -> sum(lam)=1 cannot flip it
        if len(fms) >= 3 and g[fms[0]] >= 3:
            big_r1_group += 1
    return df, n_rows, sizes, n_mol_group, n2_rank12, immovable, big_r1_group


for c in CAND:
    p = ROOT / c
    if not p.exists():
        print(f"{c}: missing")
        continue
    try:
        df, n_rows, sizes, n_mol_group, n2_rank12 = stats(p)
    except Exception as e:
        print(f"{c}: {type(e).__name__} {e}")
        continue
    tot = sum(sizes.values())
    print(f"{c}: rows={len(df)} usable={n_rows} groups>=2={tot} mols_with_group={n_mol_group} "
          f"rank1==rank2 formula={n2_rank12}")
    print("   group sizes:", dict(sorted(sizes.items())[:8]))

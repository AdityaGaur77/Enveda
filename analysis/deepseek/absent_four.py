"""TASK_ABSENT part A: the 4 molecules with no truth row in their candidate list.

Also: adduct/formula sanity for the truth, and whether the truth structure is in the
pool but gated out (mass / adduct / canonical key).
"""
import pathlib
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")

R = pathlib.Path(r"C:\Users\adity\Downloads\Enveda")
OUT = R / "analysis/deepseek/work/absent"
OUT.mkdir(parents=True, exist_ok=True)

S = pd.read_parquet(R / "analysis/deepseek/work/budget/sim_ranks.parquet")
T = pd.read_parquet(R / "analysis/deepseek/work/budget/sim_truth.parquet")
Rr = pd.read_parquet(R / "analysis/deepseek/work/budget/sim_rank_rows.parquet")

have = set(zip(Rr.mid, Rr.shard))
T["has_row"] = [(m, s) in have for m, s in zip(T.mid, T.shard)]
print("molecules", len(T), "| with a truth candidate row", int(T.has_row.sum()),
      "| no row", int((~T.has_row).sum()))
print("S rank==0:", int((S["rank"] <= 0).sum()), "| missing-row set == rank0 set:",
      set(zip(T.loc[~T.has_row, "mid"], T.loc[~T.has_row, "shard"])) ==
      set(zip(S.loc[S["rank"] <= 0, "mid"], S.loc[S["rank"] <= 0, "shard"])))

# adduct / precursor from the source spectra
tr = pd.read_parquet(R / "data/train.parquet",
                     columns=["inchikey14", "smiles", "adduct", "precursor_mz", "ionization_mode"])
tr["ik14"] = tr.inchikey14.astype(str).str[:14]
tr = tr.drop_duplicates("ik14").set_index("ik14")

pm = pd.read_parquet(R / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet")
pm["key"] = pm.key.astype(str)
pm["smiles"] = pm.smiles.astype(str)
pm["formula"] = pm.formula.astype(str)
pm["mass"] = pd.to_numeric(pm["mass"], errors="coerce")

# formula -> sorted masses for window sizing
wins = {f: np.sort(g["mass"].dropna().values.astype(float))
        for f, g in pm.groupby("formula", sort=False)}
pm_smiles = set(pm.smiles)

A = T[~T.has_row].copy()
rows = []
print("\n=== the absent truths ===")
for r in A.to_dict("records"):
    m = Chem.MolFromSmiles(str(r["smiles"]))
    f = CalcMolFormula(m) if m else None
    mw = ExactMolWt(m) if m else float("nan")
    cand = Rr[(Rr.mid == r["mid"]) & (Rr.shard == r["shard"])]
    src_meta = tr.loc[r["key"]] if r["key"] in tr.index else None
    adduct = src_meta["adduct"] if src_meta is not None else None
    pmz = float(src_meta["precursor_mz"]) if src_meta is not None else float("nan")
    in_pool_key = r["key"] in set(pm.key)
    in_pool_smi = str(r["smiles"]) in pm_smiles
    a = wins.get(f, None)
    nwin = {}
    if a is not None:
        for ppm in (2, 5, 10):
            tol = mw * ppm * 1e-6
            nwin[ppm] = int(np.searchsorted(a, mw + tol, "right") - np.searchsorted(a, mw - tol, "left"))
    print(f"\n{r['mid']} shard {r['shard']} src {r['src']} cls1 {r['cls1']}")
    print(f"  key {r['key']}  smiles {r['smiles'][:80]}")
    print(f"  formula {f}  M {mw:.4f}  adduct {adduct}  precursor_mz {pmz:.4f}")
    print(f"  candidate rows {len(cand)}  formulas {sorted(cand.formula.dropna().unique())[:5] if len(cand) else []}")
    print(f"  in pool by canonical key {in_pool_key} | by verbatim smiles {in_pool_smi}")
    print(f"  pool window of own formula at 2/5/10 ppm: {nwin}")
    rows.append(dict(mid=r["mid"], shard=r["shard"], src=r["src"], key=r["key"], formula=f, mass=mw,
                     adduct=adduct, precursor_mz=pmz, n_cand=len(cand),
                     cand_formulas=";".join(sorted(cand.formula.dropna().unique())[:5]),
                     in_pool_key=in_pool_key, in_pool_smiles=in_pool_smi,
                     win2=nwin.get(2), win5=nwin.get(5), win10=nwin.get(10)))

pd.DataFrame(rows).to_parquet(OUT / "absent_four.parquet", index=False)

# how many of the whole 694 have a usable adduct + formula window?
print("\n=== pool membership across all 694 ===")
allk = set(pm.key)
allsm = set(pm.smiles)
T["in_pool_key"] = [k in allk for k in T.key]
T["in_pool_smiles"] = [s in allsm for s in T.smiles.astype(str)]
print("truth in pool by canonical key:", T.in_pool_key.mean().round(4), int(T.in_pool_key.sum()))
print("truth in pool by verbatim SMILES:", T.in_pool_smiles.mean().round(4), int(T.in_pool_smiles.sum()))
print("\ncross-tab (in pool key, has row):")
print(pd.crosstab(T.in_pool_key, T.has_row).to_string())

"""How big is the truth-formula subgroup inside each +-10 ppm PubChem window?

Formula-only pass over all 100 big_depth windows: parse every stored SMILES, compute the
molecular formula, dedupe by raw PubChem key, and record
  n_rows / n_keys / n_formulas,
  the truth formula's row count, unique-key count and share,
  the truth's unique-key rank by *popularity* inside its own formula subgroup,
  the size distribution of the window's formula groups.
No model involved -- this is the hard ceiling of any formula-restriction rescue.
"""
from __future__ import annotations

import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
POP = ROOT / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
_W = {}


def _init():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    _W["Chem"] = Chem
    _W["formula"] = CalcMolFormula
    _W["mass"] = np.load(PC / "pc_mass.npy", mmap_mode="r")
    _W["off"] = np.load(PC / "pc_off.npy", mmap_mode="r")
    _W["buf"] = np.load(PC / "pc_smiles.npy", mmap_mode="r")
    _W["ik"] = np.load(POP / "pc_ik14.npy", mmap_mode="r")
    _W["ls"] = np.load(POP / "pc_lsid.npy", mmap_mode="r")
    _W["lp"] = np.load(POP / "pc_lpmid.npy", mmap_mode="r")


def job(task):
    key, lo, hi, truth_formula = task
    t0 = time.time()
    mass, off, buf = _W["mass"], _W["off"], _W["buf"]
    o = np.asarray(off[lo:hi + 1], np.int64)
    raw = bytes(buf[o[0]:o[-1]])
    base = o[0]
    Chem, calc = _W["Chem"], _W["formula"]
    ik, ls, lp = _W["ik"], _W["ls"], _W["lp"]
    # per key: best popularity row, formula of that row
    best = {}
    n_bad = 0
    for i in range(hi - lo):
        s = raw[o[i] - base:o[i + 1] - base].decode("ascii", "ignore")
        m = Chem.MolFromSmiles(s)
        if m is None:
            n_bad += 1
            continue
        k = ik[lo + i].decode("ascii", "ignore")
        p = float(ls[lo + i]) + float(lp[lo + i])
        f = calc(m)
        if k not in best or p > best[k][0]:
            best[k] = (p, f)
    if not best:
        return dict(key=key, error="empty", secs=time.time() - t0)
    keys = list(best)
    formulas = np.array([best[k][1] for k in keys], dtype=object)
    pops = np.array([best[k][0] for k in keys], np.float64)
    vc = pd.Series(formulas).value_counts()
    tmask = formulas == truth_formula
    n_tf = int(tmask.sum())
    tpop_rank = None
    if n_tf:
        tpop = pops[tmask]
        my = pops[keys.index(key)] if key in best else None
        if my is not None:
            # 1 + number of formula-isomers more popular than the truth
            tpop_rank = 1 + int((tpop > my).sum() + ((tpop == my) & (np.array(keys)[tmask] != key)).sum())
    return dict(
        key=key, n_rows=hi - lo, n_keys=len(best), n_formulas=int(len(vc)),
        n_bad=n_bad, truth_formula=truth_formula, truth_keys=n_tf,
        truth_share_keys=(n_tf / len(best)) if best else None,
        truth_pop_rank_in_formula=tpop_rank,
        max_group=int(vc.iloc[0]) if len(vc) else 0,
        top1_formula=str(vc.index[0]) if len(vc) else None,
        top1_is_truth=(str(vc.index[0]) == truth_formula) if len(vc) else None,
        formula_groups={str(k): int(v) for k, v in vc.head(12).items()},
        secs=time.time() - t0,
    )


def main():
    pop = pd.read_parquet(W / "big_depth_population.parquet")
    win = pd.read_parquet(W / "big_depth_windows.parquet")
    tr = pd.read_parquet(ROOT / "data/train.parquet",
                         columns=["inchikey14", "molecular_formula"],
                         filters=[("inchikey14", "in", pop.key.tolist())])
    tr["inchikey14"] = tr.inchikey14.astype(str)
    tf = tr.groupby("inchikey14").molecular_formula.agg(lambda v: v.iloc[0]).to_dict()
    w = win.set_index("key")
    tasks = [(str(r.key), int(w.loc[str(r.key), "lo"]), int(w.loc[str(r.key), "hi"]), tf[str(r.key)])
             for r in pop.itertuples(index=False) if str(r.key) in tf and str(r.key) in w.index]
    print("tasks", len(tasks), flush=True)
    t0 = time.time()
    with Pool(8, initializer=_init) as P:
        res = P.map(job, tasks, chunksize=1)
    df = pd.DataFrame(res)
    print("wall", round(time.time() - t0, 1), "s")
    print(df[["n_rows", "n_keys", "n_formulas", "truth_keys", "truth_share_keys",
              "truth_pop_rank_in_formula", "max_group"]].describe().to_string())
    print("\ntop1 formula by size is the truth formula:", float(df.top1_is_truth.mean()))
    print("truth formula share of keys quantiles:",
          df.truth_share_keys.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(3).to_dict())
    print("truth_keys quantiles:",
          df.truth_keys.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(1).to_dict())
    (W / "formula_groups.json").write_text(json.dumps(dict(
        n=len(df), rows=df.to_dict("records")), indent=2), encoding="utf-8")
    print("saved", W / "formula_groups.json")


if __name__ == "__main__":
    main()

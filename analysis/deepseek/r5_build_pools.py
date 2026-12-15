"""Build same-formula candidate pools for the R5-deep held-out queries.

Pool = union of
  * PubChem tier rows in +/-10 ppm of the query exact mass with exactly the query formula
  * casmi26-v2-pool (710 k) rows with the query formula
  * COCONUT rows in +/-10 ppm with exactly the query formula
Dedup by raw InChIKey14.  Full pool capped at 2000 (random, truth kept).  Also saves a
300-deep sample (primary) and a 1000-deep sample (deep subset) so all arms see one universe.

Usage: python analysis/deepseek/r5_build_pools.py [n_queries] [workers]
"""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
WORK = R / "analysis/deepseek/work"
PC = R / "ext/ahmedberatozer__casmi26-pubchem-tier"
POP = R / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
COCO = R / "ext/prvsiyan__coconut-casmi26-candidates"
POOL = R / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet"
PPM = 10.0
CAP = 2000
_W = {}


def _init():
    sys.path.insert(0, str(R / "ext/ahmedberatozer__casmi26-v4b-models/code"))
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    _W["Chem"] = Chem
    _W["md"] = rdMolDescriptors
    _W["mass"] = np.load(PC / "pc_mass.npy", mmap_mode="r")
    _W["off"] = np.load(PC / "pc_off.npy", mmap_mode="r")
    _W["buf"] = np.load(PC / "pc_smiles.npy", mmap_mode="r")
    _W["ik"] = np.load(POP / "pc_ik14.npy", mmap_mode="r")
    _W["ls"] = np.load(POP / "pc_lsid.npy", mmap_mode="r")
    _W["lp"] = np.load(POP / "pc_lpmid.npy", mmap_mode="r")
    _W["coco_mass"] = np.load(COCO / "coco_mass.npy")
    coco = pd.read_pickle(COCO / "coco_meta.pkl")
    _W["coco_keys"] = np.asarray(coco["keys"])
    _W["coco_smiles"] = np.asarray(coco["smiles"])
    pool = pd.read_parquet(POOL, columns=["key", "smiles", "formula"])
    _W["pool_by_f"] = {f: g for f, g in pool.groupby("formula")}


def _window(target, ppm=PPM):
    mass, off, buf = _W["mass"], _W["off"], _W["buf"]
    tol = target * ppm * 1e-6
    lo = int(np.searchsorted(mass, target - tol, "left"))
    hi = int(np.searchsorted(mass, target + tol, "right"))
    if hi <= lo:
        return lo, hi, []
    o = np.asarray(off[lo:hi + 1], np.int64)
    raw = bytes(buf[o[0]:o[-1]])
    base = o[0]
    return lo, hi, [raw[o[i] - base:o[i + 1] - base].decode("ascii", "ignore") for i in range(hi - lo)]


def job(task):
    qk, qsmi, qformula, qmass, seed = task
    t0 = time.time()
    Chem, md = _W["Chem"], _W["md"]
    cand = {}  # key -> [smiles, src, pop]
    n_pc = n_pcf = n_pool = n_coco = 0

    lo, hi, smis = _window(float(qmass))
    ik = _W["ik"]
    keys = [ik[lo + i].decode("ascii", "ignore") for i in range(len(smis))]
    pop = np.asarray(_W["ls"][lo:hi], np.float64) + np.asarray(_W["lp"][lo:hi], np.float64)
    n_pc = len(smis)
    for k, s, p in zip(keys, smis, pop):
        if k in cand:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        if md.CalcMolFormula(mol) != qformula:
            continue
        n_pcf += 1
        cand[k] = [s, "pubchem", float(p)]

    g = _W["pool_by_f"].get(qformula)
    if g is not None:
        n_pool = len(g)
        for k, s in zip(g.key.astype(str), g.smiles.astype(str)):
            if k not in cand:
                cand[k] = [s, "pool", 0.0]

    cm = _W["coco_mass"]
    tol = float(qmass) * PPM * 1e-6
    ci = np.flatnonzero((cm >= float(qmass) - tol) & (cm <= float(qmass) + tol))
    for i in ci[:4000]:
        k = str(_W["coco_keys"][i]); s = str(_W["coco_smiles"][i])
        if k in cand:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None or md.CalcMolFormula(mol) != qformula:
            continue
        n_coco += 1
        cand[k] = [s, "coconut", 0.0]

    items = list(cand.items())
    full = len(items)
    truth_in = qk in cand
    rng = np.random.default_rng(seed)
    if full > CAP:
        idx = rng.choice(full, CAP, replace=False)
        keep = set(idx.tolist())
        if truth_in:
            ti = next(i for i, it in enumerate(items) if it[0] == qk)
            if ti not in keep:
                keep.discard(int(idx[0])); keep.add(ti)
        items = [items[i] for i in keep]
    # order invariant to truth position: sort by key
    items.sort(key=lambda kv: kv[0])
    keys_ = [kv[0] for kv in items]
    smis_ = [kv[1][0] for kv in items]
    src_ = [kv[1][1] for kv in items]
    pops_ = [kv[1][2] for kv in items]
    out = dict(qk=qk, qsmi=qsmi, qformula=qformula, qmass=float(qmass),
               n_pc=n_pc, n_pc_formula=n_pcf, n_pool_formula=n_pool, n_coco_formula=n_coco,
               full=full, capped=len(items), truth_in=bool(truth_in),
               keys=keys_, smiles=smis_, src=src_, pop=pops_, secs=round(time.time() - t0, 2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="?", type=int, default=0)
    ap.add_argument("workers", nargs="?", type=int, default=8)
    ap.add_argument("--q", default="r5_queries.parquet")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    q = pd.read_parquet(WORK / a.q)
    if a.n:
        q = q.head(a.n)
    tasks = [(str(r.key), str(r.smiles), str(r.formula), float(r.exact_mass), 1000 + i)
             for i, r in enumerate(q.itertuples(index=False))]
    print("pools for", len(tasks), "queries", a.workers, "workers", flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=_init) as P:
        res = P.map(job, tasks, chunksize=2)
    dt = time.time() - t0
    n = len(res)
    print("full sizes: median %d  p10 %d  p90 %d  min %d  max %d" % (
        np.median([r["full"] for r in res]), np.percentile([r["full"] for r in res], 10),
        np.percentile([r["full"] for r in res], 90), min(r["full"] for r in res),
        max(r["full"] for r in res)))
    print("truth in pool: %d/%d = %.3f" % (sum(r["truth_in"] for r in res), n,
                                           np.mean([r["truth_in"] for r in res])))
    print("capped sizes median", np.median([r["capped"] for r in res]))
    print("time", round(dt, 1), "s  per query", round(dt / n, 2))
    json.dump({k: [r[k] for r in res] for k in ("qk", "full", "capped", "truth_in", "n_pc", "n_pc_formula",
                                                 "n_pool_formula", "n_coco_formula", "secs")},
              open(WORK / ("r5_pool_stats%s.json" % a.tag), "w"), indent=0)
    # candidate table
    rows = []
    for r in res:
        for k, s, src, p in zip(r["keys"], r["smiles"], r["src"], r["pop"]):
            rows.append((r["qk"], k, s, src, p))
    df = pd.DataFrame(rows, columns=["qk", "ck", "smiles", "src", "pop"])
    df.to_parquet(WORK / ("r5_pool_cands%s.parquet" % a.tag))
    print("cands", len(df), "unique smiles", df.smiles.nunique())


if __name__ == "__main__":
    main()

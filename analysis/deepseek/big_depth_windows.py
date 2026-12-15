"""Cheap pre-flight: truth presence and popularity rank in the exact +/-10 ppm tier windows."""
from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
POP = ROOT / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
PPM = 10.0

mass = np.load(PC / "pc_mass.npy", mmap_mode="r")
ik = np.load(POP / "pc_ik14.npy", mmap_mode="r")
ls = np.load(POP / "pc_lsid.npy", mmap_mode="r")
lp = np.load(POP / "pc_lpmid.npy", mmap_mode="r")
pop = pd.read_parquet(ROOT / "analysis/deepseek/work/big_depth_population.parquet")
rows = []
t0 = time.time()
for i, r in enumerate(pop.itertuples(index=False)):
    lo = int(np.searchsorted(mass, r.mass * (1 - PPM / 1e6), "left"))
    hi = int(np.searchsorted(mass, r.mass * (1 + PPM / 1e6), "right"))
    keys = np.asarray(ik[lo:hi])
    p = np.asarray(ls[lo:hi], np.float64) + np.asarray(lp[lo:hi], np.float64)
    # first (highest-prior) row for each key
    order = np.argsort(-p, kind="stable")
    first = {}
    for j in order:
        k = keys[j].decode("ascii", "ignore")
        if k and k not in first:
            first[k] = j
    truth = str(r.key)
    rank_raw = None
    rank_log = None
    if truth in first:
        rank_raw = list(first).index(truth) + 1
        pl = np.log1p(np.asarray(ls[lo:hi], np.float32)) + np.log1p(np.asarray(lp[lo:hi], np.float32))
        ol = np.argsort(-pl, kind="stable")
        seen = {}
        for j in ol:
            k = keys[j].decode("ascii", "ignore")
            if k and k not in seen:
                seen[k] = j
        rank_log = list(seen).index(truth) + 1
    rows.append(dict(key=r.key, sanpier_key=truth, mass=r.mass, lo=lo, hi=hi, n_rows=hi - lo,
                     n_keys=len(first), found=truth in first, rank_pop_raw=rank_raw, rank_pop_log=rank_log))
    if (i + 1) % 10 == 0:
        print(i + 1, f"{time.time()-t0:.1f}s", flush=True)
d = pd.DataFrame(rows)
d.to_parquet(ROOT / "analysis/deepseek/work/big_depth_windows.parquet", index=False)
print(d[["n_rows", "n_keys", "found", "rank_pop_raw", "rank_pop_log"]].describe().to_string())
print("found", d.found.sum(), "/", len(d))
print("top60 raw", (d.rank_pop_raw <= 60).mean(), "top60 log", (d.rank_pop_log <= 60).mean())
print("median keys", d.n_keys.median(), "median rows", d.n_rows.median())

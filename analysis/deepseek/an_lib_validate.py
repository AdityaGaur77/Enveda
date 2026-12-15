"""Validate the external library build: for keys present in BOTH train and ext, the two consensus
spectra should be near-identical (same source spectra, built by the same reducer). Also report how many
bench queries have their own compound (any spectrum) inside each library."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
from an_lib_build import ADDUCTS, load_part, merge, notebook_nnet  # noqa: E402

ns = notebook_nnet()
tr, _ = load_part("train_full")
ex, exst = load_part("ext")
pop = pd.read_parquet(ROOT / "analysis/deepseek/work/big_depth_population.parquet")

rows = []
for ad in ADDUCTS:
    t = tr[ad]
    e = ex[ad]
    tmap = {str(k): i for i, k in enumerate(t["ik"])}
    common = [(str(k), i, tmap[str(k)]) for i, k in enumerate(e["ik"]) if str(k) in tmap]
    print(ad, "ext groups", len(e["prec"]), "shared with train", len(common))
    for ik, ie, it in common[:400]:
        le = (e["bins"][e["ptr"][ie]:e["ptr"][ie + 1]] / 100.0, e["amp"][e["ptr"][ie]:e["ptr"][ie + 1]], float(e["prec"][ie]))
        lt = (t["bins"][t["ptr"][it]:t["ptr"][it + 1]] / 100.0, t["amp"][t["ptr"][it]:t["ptr"][it + 1]], float(t["prec"][it]))
        c, m = ns["modified_cosine"](le, lt)
        rows.append((ad, ik, c, m, len(le[0]), len(lt[0]), abs(le[2] - lt[2])))

D = pd.DataFrame(rows, columns=["adduct", "ik", "cos", "matches", "n_ext", "n_train", "dprec"])
print(D.cos.describe().round(3).to_dict())
print("share of shared-key pairs with cos >= 0.9:", round(float((D.cos >= 0.9).mean()), 3))
print("median cosine by adduct", D.groupby("adduct").cos.median().round(3).to_dict())

bench = set(pop.key.astype(str))
for name, lib in (("train_full", tr), ("ext", ex)):
    iks = set(str(x) for ad in ADDUCTS for x in lib[ad]["ik"])
    print(name, "bench compounds with any library spectrum:", len(bench & iks), "/", len(bench))

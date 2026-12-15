"""Self-test: merge_list == variants.merged_rank arithmetic; detect_losses smoke."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import analog_variants as av
import an_loss_bench as B

# merge equivalence
rng = np.random.default_rng(0)
for trial in range(2000):
    n = int(rng.integers(0, 30))
    pool = [f"k{i:03d}" for i in range(n + 8)]
    rng.shuffle(pool)
    base = pool[:25]
    new = [k for k in pool[25:]] + [f"new{j}" for j in range(int(rng.integers(0, 6)))]
    rng.shuffle(new)
    truth = pool[int(rng.integers(0, len(pool)))]
    if new and rng.random() < 0.3:
        new[int(rng.integers(0, len(new)))] = truth
    new = [k for k in new if k not in set(base)]  # the harness pre-filters, like the shipped cell
    new = list(dict.fromkeys(new))                # cand is deduped upstream (dedup_order)
    r1 = av.merged_rank(base, new[:5], (2, 4, 6, 8, 10), truth)
    lst = B.merge_list(base, new, (2, 4, 6, 8, 10))
    r2 = lst.index(truth) + 1 if truth in lst else None
    assert r1 == r2, (base, new, truth, r1, r2)
print("merge arithmetic: OK (2000 trials)")

# stable_demote sanity
lst = ["a", "b", "c", "d"]
assert B.stable_demote(lst, {"b"}) == ["a", "c", "d", "b"]
assert B.stable_demote(lst, set()) == lst
assert B.stable_demote(lst, {"a", "b", "c", "d"}) == lst
print("stable_demote: OK")

# detect_losses smoke on real bench spectra
import pandas as pd
sp = pd.read_parquet(ROOT / "analysis/deepseek/work/big_depth_tims_spectra.parquet")
pop = pd.read_parquet(ROOT / "analysis/deepseek/work/big_depth_population.parquet")
mass = dict(zip(pop.key.astype(str), pop.mass))
sp["inchikey14"] = sp.inchikey14.astype(str)
n_any = 0
for ik, g in list(sp.groupby("inchikey14"))[:20]:
    spectra = [dict(mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities,
                    precursor_mz=float(r.precursor_mz), adduct=r.adduct,
                    neutral=float(mass[ik])) for r in g.itertuples(index=False)]
    mrl = B.detect_losses(spectra)
    hits = [(B.LOSSES[j][0], round(float(mrl[j]), 3)) for j in range(len(mrl)) if mrl[j] > 0]
    if hits:
        n_any += 1
    print(ik, hits)
print("molecules with >=1 raw loss match (no floor):", n_any, "/20")

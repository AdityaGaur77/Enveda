"""Offline, MSG-free test of the real PS use case: a one-step derivative's spectrum vs its parent's library spectrum.

1. Sample measured pool structures (the VT tier's parents) from the local pool_meta.
2. Generate their one-step derivatives with the pipeline's own transform table (casmi.derive, 46 reactions).
3. Keep derivative structures that also have competition-train spectra.
4. Compare the derivative's consensus spectrum with its parent's library consensus (the PS modified cosine) against
   a random other parent's spectrum, same adduct. No MassSpecGym rows; competition train only.

Run: py -3.14 -X utf8 analysis/deepseek/parent512_deriv.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "ext/ahmedberatozer__casmi26-v3-models/code"))
from casmi import chem as cchem, derive  # noqa: E402

VC = ROOT / "analysis/deepseek/work/parent512/e365_vt_core.py"
OUT = ROOT / "analysis/deepseek/work/parent512/parent512_deriv.txt"
RNG = np.random.default_rng(11)
N_PARENTS = 250

spec = importlib.util.spec_from_file_location("vt_core_ps", VC)
vc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vc)

keyfn = getattr(cchem, "score_key", None)
print("score_key:", keyfn)

pm = pd.read_parquet(ROOT / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet",
                     columns=["key", "smiles", "train_sid", "mass"])
pm = pm[(pm.train_sid >= 0) & pm.smiles.notna()]
print("measured pool structures:", len(pm))
idx = RNG.choice(len(pm), size=min(N_PARENTS, len(pm)), replace=False)
par = pm.iloc[idx].reset_index(drop=True)

# ---- one-step derivatives -------------------------------------------------------------------------
pairs = []          # (parent_key, product_key)
n_try = n_prod = 0
for r in par.itertuples():
    mol = Chem.MolFromSmiles(str(r.smiles))
    if mol is None:
        continue
    for name in derive._TRANSFORMS:
        n_try += 1
        try:
            prods = derive.apply_transform(mol, name)
        except Exception:
            continue
        for p in prods or []:
            n_prod += 1
            smi = Chem.MolToSmiles(p)
            k = keyfn(smi) if keyfn else (Chem.MolToInchiKey(p)[:14] if p else None)
            if k and k != r.key:
                pairs.append((r.key, k))
pairs = sorted(set(pairs))
print("transform applications:", n_try, "products:", n_prod, "unique parent-product pairs:", len(pairs))

need = {k for pr in pairs for k in pr}
tr = pd.read_parquet(ROOT / "data/train.parquet",
                     columns=["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
tr = tr[tr.adduct.isin(vc.PS_ADD) & tr.inchikey14.isin(need)]
print("competition-train rows for the sampled keys:", len(tr), "distinct keys", tr.inchikey14.nunique())

lib = {}
for (ik, ad), g in tr.groupby(["inchikey14", "adduct"], sort=False):
    rows = [(float(p), np.asarray(m, np.float64), np.asarray(i, np.float64))
            for p, m, i in zip(g.precursor_mz.values, g.ms2_mzs.values, g.ms2_normalized_intensities.values)]
    c = vc.ps_consensus(rows)
    if c is not None:
        lib[(ik, ad)] = c
print("consensus spectra:", len(lib))

# ---- score derivative query vs its parent vs a random parent (same adduct) -------------------------
have = {}
for (ik, ad) in lib:
    have.setdefault(ik, set()).add(ad)

true_s, rand_s, true_n = [], [], []
used = 0
for pk, dk in pairs:
    for ad in have.get(dk, ()):
        if (pk, ad) not in lib:
            continue
        sc, n = vc.ps_modcos(lib[(dk, ad)], lib[(pk, ad)])
        true_s.append(sc); true_n.append(n)
        # random parent from the sampled set with the same adduct and a different key
        while True:
            rk = str(par.key.iloc[int(RNG.integers(0, len(par)))])
            if rk != pk and (rk, ad) in lib:
                break
        sc2, _ = vc.ps_modcos(lib[(dk, ad)], lib[(rk, ad)])
        rand_s.append(sc2)
        used += 1
print("scored derivative-parent pairs:", used)

t = np.array(true_s); r = np.array(rand_s); pk_n = np.array(true_n)
gated = np.where(pk_n >= 4, t, 0.0)
lines = [
    f"parents sampled: {len(par)}; one-step pairs in train: {len(pairs)}; scored with both spectra: {used}",
    f"derivative -> its parent:      median {np.median(t):.3f}  mean {t.mean():.3f}  >=0.5 {np.mean(t >= 0.5):.1%}  >=0.8 {np.mean(t >= 0.8):.1%}",
    f"derivative -> random parent:   median {np.median(r):.3f}  mean {r.mean():.3f}  >=0.5 {np.mean(r >= 0.5):.1%}",
    f"matched peaks (true): median {np.median(pk_n):.0f}  >=4 {np.mean(pk_n >= 4):.1%}",
    f"after minm=4 gate: median {np.median(gated):.3f}  mean {gated.mean():.3f}",
    f"AUC(true > random): {np.mean(t[:, None] > r[None, :]):.3f}",
]
txt = "\n".join(lines)
OUT.write_text(txt + "\n", encoding="utf-8")
print(txt)

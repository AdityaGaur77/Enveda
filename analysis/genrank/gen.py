"""genrank step 1: generate candidates by editing spectrum-retrieved analog parents (hardbench np stratum).

Parents: work/genrank/parents_k20.parquet (analysis/genrank/retrieve_k20.py = siteloc retrieve with KEEP=20; the truth
library key and every stereo/tautomer copy of it are excluded from retrieval). Parents are de-duplicated by metric key.
Generation: v4b casmi/derive.py + gen_reach.EXTRA + gen_reach2.NEW (fixed vocabulary), max 2 steps,
delta = target_mass (precursor-derived neutral mass) - parent exact mass. Products: RDKit sanitizable, exact mass
within 5 ppm of target_mass, metric key = tautomer-canonical InChIKey14 (pool key recipe, chem.score_key).

Outputs (work/genrank/):
  products.parquet  one row per (mid, product key) with the best (lowest) parent rank that produced it, parent modcos,
                    Tanimoto to that parent, max Tanimoto over all parents producing it, in_pool flag (key in the +-10
                    ppm pool window), is_truth (key == truth metric key)
  funnel_mol.parquet one row per (mid, parent rank): parent-truth Tanimoto, truth expressible from this parent
                    (formula difference equals a 1-2 step rule combination), n products

fiora_venv python -I -X utf8 analysis/genrank/gen.py [--n 0] [--procs 14]
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/genrank'
HB = f'{ROOT}/work/hardbench'
PPM = 5.0
MAXRXN = 200
TAUT_MAX = 50
MAX_HEAVY = 80        # parents above this heavy-atom count are skipped (tautomer canonicalisation blow-up)
_G = {}


def _init():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    sys.path.insert(0, f'{ROOT}/analysis/class3')
    import gen_reach as G
    import gen_reach2 as G2
    D = G.D
    for k, v in G.EXTRA.items():
        D._TRANSFORMS[k] = v
    D._TRANSFORMS.update(G2.NEW)
    D._COMBOS = None; D._RXN.clear()
    D.apply_transform = _apply_capped                     # bound RunReactants on big polyfunctional parents
    # formula-delta signatures of every 1-2 step combination (for "expressible")
    names = list(D._TRANSFORMS)
    sigs = set()
    for a in names:
        sigs.add(_sig(D._TRANSFORMS[a][1]))
        for b in names:
            d = dict(D._TRANSFORMS[a][1])
            for e, v in D._TRANSFORMS[b][1].items():
                d[e] = d.get(e, 0) + v
            sigs.add(_sig(d))
    _G.update(D=D, sigs=sigs)


def _apply_capped(mol, name, max_products=64):
    """derive.apply_transform with RunReactants(maxProducts=MAXRXN) (same products when a site count is small)."""
    from rdkit import Chem
    rxn = _G['D']._rxn(name)
    out, seen = [], set()
    try:
        prods = rxn.RunReactants((mol,), MAXRXN)
    except Exception:
        return out
    for p in prods:
        m = p[0]
        try:
            Chem.SanitizeMol(m); s = Chem.MolToSmiles(m)
        except Exception:
            continue
        if s in seen:
            continue
        seen.add(s); out.append(m)
        if len(out) >= max_products:
            break
    return out


def _sig(d):
    return tuple(sorted((e, v) for e, v in d.items() if v))


def _formula_counts(m):
    from rdkit import Chem
    mh = Chem.AddHs(m)
    c = {}
    for a in mh.GetAtoms():
        c[a.GetSymbol()] = c.get(a.GetSymbol(), 0) + 1
    return c


def _key(m):
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    if 'te' not in _G:
        te = rdMolStandardize.TautomerEnumerator(); te.SetMaxTautomers(TAUT_MAX); te.SetMaxTransforms(TAUT_MAX)
        _G['te'] = te
    try:
        return Chem.MolToInchiKey(_G['te'].Canonicalize(m))[:14]
    except Exception:
        return None


def _keys(m):
    """(tautomer key with a bounded enumerator, plain InChIKey14). Full enumeration takes up to minutes per
    polyphenol glycoside; a product counts as the truth / as in the pool if EITHER key matches."""
    from rdkit import Chem
    try:
        plain = Chem.MolToInchiKey(m)[:14]
    except Exception:
        plain = None
    return _key(m), plain


def job(j):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Descriptors import ExactMolWt
    D, sigs = _G['D'], _G['sigs']
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mid, target, tkeys, tsmi, pool_keys, parents = j
    t_start = time.time()
    mt = Chem.MolFromSmiles(tsmi)
    tfc = _formula_counts(mt); tfp = gen.GetFingerprint(mt)
    tkeys = set(tkeys) | {x for x in _keys(mt) if x}
    prows, frows = {}, []
    tol = PPM * 1e-6 * target
    for prank, psmi, modcos in parents:
        pm = Chem.MolFromSmiles(psmi)
        if pm is None or pm.GetNumHeavyAtoms() > MAX_HEAVY:
            continue
        pfp = gen.GetFingerprint(pm)
        pfc = _formula_counts(pm)
        diff = {e: tfc.get(e, 0) - pfc.get(e, 0) for e in set(tfc) | set(pfc)}
        sig = _sig(diff)
        expr = (sig in sigs) if sig else any(s == () for s in sigs)
        delta = target - ExactMolWt(pm)
        try:
            prods = D.derive(psmi, delta, tol=0.004, max_steps=2, max_per_analog=300)
        except Exception:
            prods = []
        n_ok = 0
        for s in prods:
            m = Chem.MolFromSmiles(s)
            if m is None or abs(ExactMolWt(m) - target) > tol:
                continue
            k, kp = _keys(m)
            if not k:
                continue
            n_ok += 1
            t = DataStructs.TanimotoSimilarity(gen.GetFingerprint(m), pfp)
            if k in prows:
                r = prows[k]; r['tani_pmax'] = max(r['tani_pmax'], t); r['n_parents'] += 1
                continue
            prows[k] = dict(mid=mid, key=k, smiles=Chem.MolToSmiles(m), prank=prank, p_modcos=modcos, tani_p=t,
                            tani_pmax=t, n_parents=1, in_pool=(k in pool_keys) or (kp in pool_keys),
                            is_truth=(k in tkeys) or (kp in tkeys))
        frows.append(dict(mid=mid, prank=prank, tani_truth=DataStructs.TanimotoSimilarity(pfp, tfp), expressible=expr,
                          parent_is_truth_key=bool(set(_keys(pm)) & tkeys), n_prod=len(prods), n_prod_ok=n_ok, delta=delta))
    dt = time.time() - t_start
    if dt > 20:
        print(f'slow {mid} {dt:.0f}s products {len(prows)}', flush=True)
    return list(prows.values()), frows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=0); ap.add_argument('--procs', type=int, default=14)
    ap.add_argument('--parents', default=f'{OUT}/parents_k20.parquet'); ap.add_argument('--tag', default='')
    a = ap.parse_args()
    M = pd.read_parquet(f'{HB}/bench_hard_mols.parquet'); M = M[M.stratum == 'np']
    P = pd.read_parquet(f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles'])
    pk, psm = P.key.values, P.smiles.values
    R = pd.read_parquet(a.parents)
    R = R.sort_values(['mid', 'prank']).drop_duplicates(['mid', 'pskey'])
    R['prank'] = R.groupby('mid').cumcount() + 1
    Rg = {m: list(zip(g.prank, g.psmiles, g.modcos)) for m, g in R.groupby('mid')}
    if a.n:
        M = M.sample(n=a.n, random_state=0)
    jobs = []
    for m in M.itertuples():
        if m.mid not in Rg:
            continue
        tkeys = {m.sanpier_key, pk[m.truth_pid]}
        jobs.append((m.mid, float(m.target_mass), tkeys, psm[m.truth_pid], set(pk[m.win_lo:m.win_hi]), Rg[m.mid]))
    t0 = time.time(); PR, FR = [], []
    with Pool(a.procs, initializer=_init) as pool:
        for i, (p, f) in enumerate(pool.imap_unordered(job, jobs, chunksize=2)):
            PR += p; FR += f
            if (i + 1) % 200 == 0:
                print(f'{i + 1}/{len(jobs)} {time.time() - t0:.0f}s products {len(PR)}', flush=True)
    PR = pd.DataFrame(PR); FR = pd.DataFrame(FR)
    PR.to_parquet(f'{OUT}/products{a.tag}.parquet'); FR.to_parquet(f'{OUT}/funnel_mol{a.tag}.parquet')
    print('mols', len(jobs), 'products', len(PR), 'truth generated (any k)', PR[PR.is_truth].mid.nunique(),
          f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()

"""graft step 3: graft products in the genrank schema, so analysis/genrank/feat.py and evaluate.py judge them like the
derive() products (same parents work/genrank/parents_k20.parquet, same molecules, same scorer and gates).

Per parent the graft list (library-count order) is cut to a cap that depends on the parent rank (CAPS): the neural
fingerprint step of feat.py costs ~75 ms per product. A parent with the target mass also gets graft_iso (move one
substituent). Flags: is_truth / in_pool use an element-graph hash pre-filter, then the tautomer-canonical InChIKey14.

Outputs work/genrank/products<tag>.parquet + funnel_mol<tag>.parquet (tag default _graft):
  funnel 'expressible' = the truth is in the UNCAPPED graft list (300) of that parent; rank_uncapped = its position.

fiora_venv python -I -X utf8 analysis/graft/gen_graft.py [--procs 12] [--n 0] [--tag _graft]
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
GR_OUT = f'{ROOT}/work/graft'
OUT = f'{ROOT}/work/genrank'
HB = f'{ROOT}/work/hardbench'
PPM = 5.0
CAPS = ((3, 15), (6, 10), (20, 6))       # parents 1-3: 15 products each, 4-6: 10, 7-20: 6
_G = {}


def cap_of(prank):
    for k, c in CAPS:
        if prank <= k:
            return c
    return 0


def _init(cmin, top):
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import graft as GR
    _G.update(GR=GR, lib=GR.SubLib(f'{GR_OUT}/sublib.parquet', cmin=cmin), top=top)


def _ghash(m):
    from rdkit.Chem import rdMolHash
    return rdMolHash.MolHash(m, rdMolHash.HashFunction.ElementGraph)


def _tkey(m):
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    if 'te' not in _G:
        _G['te'] = rdMolStandardize.TautomerEnumerator()
    try:
        return Chem.MolToInchiKey(_G['te'].Canonicalize(m))[:14]
    except Exception:
        return None


def job(j):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Descriptors import ExactMolWt
    GR, lib = _G['GR'], _G['lib']
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mid, target, tsmi, tkeys, win_smiles, pool_keys, parents = j
    mt = Chem.MolFromSmiles(tsmi); Chem.RemoveStereochemistry(mt)
    th, tk, tfp = _ghash(mt), _tkey(mt), gen.GetFingerprint(mt)
    tkeys = set(tkeys) | {tk}
    whash = set()
    for s in win_smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            Chem.RemoveStereochemistry(m); whash.add(_ghash(m))
    tol = PPM * 1e-6 * target
    prows, frows = {}, []
    for prank, psmi, modcos in parents:
        pm = Chem.MolFromSmiles(psmi)
        if pm is None:
            continue
        pfp = gen.GetFingerprint(pm)
        delta = target - ExactMolWt(pm)
        gp = GR.graft(psmi, delta, lib, tol=tol, top_per_site=_G['top'], max_products=300)
        if abs(delta) <= tol:
            have = {x[0] for x in gp}
            gp = sorted(gp + [x for x in GR.graft_iso(psmi, lib) if x[0] not in have], key=lambda x: -x[1])[:300]
        cap = cap_of(prank)
        rank_unc, n_ok = 0, 0
        for pos, (smi, sc, edit) in enumerate(gp):
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            h = _ghash(m)
            if pos >= cap and (rank_unc or h != th):
                continue                          # beyond the cap: only look for the rank of the truth
            k = _tkey(m) if (h == th or h in whash) else None
            is_t = k is not None and k in tkeys
            if is_t and not rank_unc:
                rank_unc = pos + 1
            if pos >= cap:
                continue
            n_ok += 1
            key = k or Chem.MolToInchiKey(m)[:14]
            t = DataStructs.TanimotoSimilarity(gen.GetFingerprint(m), pfp)
            if key in prows:
                r = prows[key]; r['tani_pmax'] = max(r['tani_pmax'], t); r['n_parents'] += 1
                continue
            prows[key] = dict(mid=mid, key=key, smiles=smi, prank=prank, p_modcos=modcos, tani_p=t, tani_pmax=t,
                              n_parents=1, in_pool=k is not None and k in pool_keys, is_truth=is_t, gscore=float(sc),
                              edit=edit)
        frows.append(dict(mid=mid, prank=prank, tani_truth=DataStructs.TanimotoSimilarity(pfp, tfp),
                          expressible=rank_unc > 0, parent_is_truth_key=False, n_prod=len(gp), n_prod_ok=n_ok,
                          delta=delta, rank_uncapped=rank_unc))
    return list(prows.values()), frows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=0); ap.add_argument('--procs', type=int, default=12)
    ap.add_argument('--parents', default=f'{OUT}/parents_k20.parquet'); ap.add_argument('--tag', default='_graft')
    ap.add_argument('--cmin', type=int, default=3); ap.add_argument('--top', type=int, default=6)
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
        jobs.append((m.mid, float(m.target_mass), psm[m.truth_pid], (m.sanpier_key, pk[m.truth_pid]),
                     list(psm[m.win_lo:m.win_hi]), set(pk[m.win_lo:m.win_hi]), Rg[m.mid]))
    t0 = time.time(); PR, FR = [], []
    with Pool(a.procs, initializer=_init, initargs=(a.cmin, a.top)) as pool:
        for i, (p, f) in enumerate(pool.imap_unordered(job, jobs, chunksize=2)):
            PR += p; FR += f
            if (i + 1) % 200 == 0:
                print(f'{i + 1}/{len(jobs)} {time.time() - t0:.0f}s products {len(PR)}', flush=True)
    PR = pd.DataFrame(PR); FR = pd.DataFrame(FR)
    PR.to_parquet(f'{OUT}/products{a.tag}.parquet'); FR.to_parquet(f'{OUT}/funnel_mol{a.tag}.parquet')
    n = len(jobs)
    print('mols', n, 'products', len(PR), 'unique smiles', PR.smiles.nunique(), 'in_pool share', round(PR.in_pool.mean(), 3),
          f'{time.time() - t0:.0f}s')
    for k in (1, 3, 6, 20):
        f = FR[FR.prank <= k]
        unc = f.groupby('mid').expressible.any().sum() / n
        cap = PR[(PR.prank <= k) & PR.is_truth].mid.nunique() / n
        print(f'parents<={k:2d}: truth generated uncapped {unc:.3f} | kept under the caps {cap:.3f}')


if __name__ == '__main__':
    main()

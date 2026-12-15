"""graft step 2: reach of the graft generator vs the rule generator derive() on hardbench molecules whose truth is
hidden (simulated class 3). Parents = spectrum-retrieved analogs with the truth excluded (siteloc / genrank retrieval).

Per (molecule, parent): products of graft (1 swap, library-ranked) and of derive (v4b rules + EXTRA + NEW, max 2 steps),
both mass-matched to the target; hit = truth among products (tautomer-canonical InChIKey14; an element-graph hash
pre-filter avoids canonicalising every product). rank_graft = position of the truth in the graft order of that parent.

fiora_venv python -I -X utf8 analysis/graft/reach.py [--n 300] [--procs 4] [--parents work/siteloc/parents.parquet]
       [--stratum np] [--tag _k3]
Output work/graft/reach<tag>.parquet + printed summary.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/graft'
HB = f'{ROOT}/work/hardbench'
PPM = 5.0
_G = {}


def _init(cmin, top_per_site, no_derive, iso=False):
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import graft as GR
    _G.update(GR=GR, lib=GR.SubLib(f'{OUT}/sublib.parquet', cmin=cmin), top=top_per_site, D=None, iso=iso)
    if not no_derive:
        sys.path.insert(0, f'{ROOT}/analysis/class3')
        import gen_reach as G
        import gen_reach2 as G2
        D = G.D
        for k, v in G.EXTRA.items():
            D._TRANSFORMS[k] = v
        D._TRANSFORMS.update(G2.NEW)
        D._COMBOS = None; D._RXN.clear()
        _G['D'] = D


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


def _is_truth(smi, th, tk):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return False
    Chem.RemoveStereochemistry(m)
    return _ghash(m) == th and _tkey(m) == tk


def job(j):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Descriptors import ExactMolWt
    GR, lib, D = _G['GR'], _G['lib'], _G['D']
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mid, target, tsmi, parents = j
    mt = Chem.MolFromSmiles(tsmi); Chem.RemoveStereochemistry(mt)
    th, tk, tfp = _ghash(mt), _tkey(mt), gen.GetFingerprint(mt)
    tol = PPM * 1e-6 * target
    rows, prods = [], []
    for prank, psmi, modcos in parents:
        pm = Chem.MolFromSmiles(psmi)
        if pm is None:
            continue
        delta = target - ExactMolWt(pm)
        t0 = time.time()
        gp = GR.graft(psmi, delta, lib, tol=tol, top_per_site=_G['top'], max_products=300)
        if _G.get('iso') and abs(delta) <= tol:
            have = {x[0] for x in gp}
            gp = sorted(gp + [x for x in GR.graft_iso(psmi, lib) if x[0] not in have], key=lambda x: -x[1])[:400]
        tg = time.time() - t0
        rank_g = next((k + 1 for k, (s, _, _) in enumerate(gp) if _is_truth(s, th, tk)), 0)
        edit = gp[rank_g - 1][2] if rank_g else ''
        prods += [(mid, prank, modcos, sm, float(sc), ed, k + 1 == rank_g) for k, (sm, sc, ed) in enumerate(gp)]
        hd, nd, td = False, 0, 0.0
        if D is not None:
            t0 = time.time()
            try:
                dp = D.derive(psmi, delta, tol=0.004, max_steps=2, max_per_analog=300)
            except Exception:
                dp = []
            dp = [s for s in dp if abs(ExactMolWt(Chem.MolFromSmiles(s)) - target) <= tol]
            td = time.time() - t0
            nd = len(dp); hd = any(_is_truth(s, th, tk) for s in dp)
        rows.append(dict(mid=mid, prank=prank, modcos=modcos, delta=delta,
                         tani_truth=DataStructs.TanimotoSimilarity(gen.GetFingerprint(pm), tfp),
                         n_graft=len(gp), rank_graft=rank_g, hit_graft=rank_g > 0, edit=edit,
                         n_derive=nd, hit_derive=hd, t_graft=tg, t_derive=td))
    return rows, prods


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=300); ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--parents', default=f'{ROOT}/work/siteloc/parents.parquet'); ap.add_argument('--tag', default='')
    ap.add_argument('--stratum', default='np'); ap.add_argument('--cmin', type=int, default=3)
    ap.add_argument('--top', type=int, default=6); ap.add_argument('--no-derive', action='store_true')
    ap.add_argument('--kmax', type=int, default=20)
    ap.add_argument('--iso', action='store_true', help='also move one substituent when the parent has the target mass')
    ap.add_argument('--source', default='spec', help="spec = spectral parents file; pool = the bench's own top same-"
                    "mass candidates by --pool-score with the truth removed (what our list holds for a class-3 query)")
    ap.add_argument('--pool-score', default='rr8')
    a = ap.parse_args()
    M = pd.read_parquet(f'{HB}/bench_hard_mols.parquet'); M = M[M.stratum == a.stratum]
    P = pd.read_parquet(f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['smiles'])
    psm = P.smiles.values
    if a.source == 'pool':
        B = pd.read_parquet(f'{HB}/bench_hard.parquet', columns=['mid', 'smiles', 'key', 'is_truth', a.pool_score])
        B = B[~B.is_truth.astype(bool)].sort_values(['mid', a.pool_score], ascending=[True, False])
        R = B.rename(columns={'smiles': 'psmiles', 'key': 'pskey', a.pool_score: 'modcos'})
        R['prank'] = R.groupby('mid').cumcount() + 1
    else:
        R = pd.read_parquet(a.parents)
        R = R.sort_values(['mid', 'prank']).drop_duplicates(['mid', 'pskey'])
        R['prank'] = R.groupby('mid').cumcount() + 1
    R = R[R.prank <= a.kmax]
    Rg = {m: list(zip(g.prank, g.psmiles, g.modcos)) for m, g in R.groupby('mid')}
    if a.n and a.n < len(M):
        M = M.sample(n=a.n, random_state=0)
    jobs = [(m.mid, float(m.target_mass), psm[m.truth_pid], Rg[m.mid]) for m in M.itertuples() if m.mid in Rg]
    t0 = time.time(); rows, PR = [], []
    with Pool(a.procs, initializer=_init, initargs=(a.cmin, a.top, a.no_derive, a.iso)) as pool:
        for i, (r, pr) in enumerate(pool.imap_unordered(job, jobs, chunksize=2)):
            rows += r; PR += pr
            if (i + 1) % 100 == 0:
                print(f'{i + 1}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
    F = pd.DataFrame(rows)
    F.to_parquet(f'{OUT}/reach{a.tag}.parquet')
    pd.DataFrame(PR, columns=['mid', 'prank', 'modcos', 'smiles', 'score', 'edit', 'is_truth']).to_parquet(
        f'{OUT}/products{a.tag}.parquet')
    nm = F.mid.nunique()
    print(f'molecules {nm} parents/mol {len(F) / nm:.1f} time {time.time() - t0:.0f}s '
          f'graft {F.t_graft.mean() * 1e3:.0f} ms/parent derive {F.t_derive.mean() * 1e3:.0f} ms/parent')
    for k in sorted({1, 3, 6, 10, 20} & set(range(1, int(F.prank.max()) + 1)) | {int(F.prank.max())}):
        g = F[F.prank <= k].groupby('mid')
        hg, hd = g.hit_graft.any(), g.hit_derive.any()
        print(f'parents<={k:2d}: reach graft {hg.mean():.3f} derive {hd.mean():.3f} either {(hg | hd).mean():.3f} '
              f'graft-only {(hg & ~hd).mean():.3f} derive-only {(hd & ~hg).mean():.3f} | products/mol median '
              f'graft {g.n_graft.sum().median():.0f} derive {g.n_derive.sum().median():.0f}')
    h = F[F.hit_graft]
    if len(h):
        print('truth rank inside the graft list of its parent: median', h.rank_graft.median(),
              'share rank<=3', round((h.rank_graft <= 3).mean(), 3), 'rank<=10', round((h.rank_graft <= 10).mean(), 3))
        print('top edits that reached the truth:'); print(h.edit.value_counts().head(25).to_string())
    print('parent Tanimoto to truth, hit vs miss (graft):', round(F[F.hit_graft].tani_truth.median(), 2),
          round(F[~F.hit_graft].tani_truth.median(), 2))


if __name__ == '__main__':
    main()

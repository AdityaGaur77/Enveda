"""big_posiso step 4: can a cheap local scorer put the reached truth above its new positional isomers?

For every hardbench molecule where step 3 reached the truth by single-substituent moves of the top-1/3
candidates, score {truth} U {new isomers} U {top-3 originals} with the untrained MetFrag-lite
frag_rescore (cfg=None, the forum default; and BASELINE_CFG for a second opinion) against the molecule's
own spectra. Report the truth's rank:
  rank_sib  : among truth + new isomers only  (pure positional-isomer discrimination)
  rank_aug  : among the augmented list (truth + isomers + top-3 originals)
  rank_full : among the whole scored cap with the isomers added
Leak-free: no trained model, truth never inserted by hand; spectra are the bench's own.
"""
import os, json, sys, time, importlib.util
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from big_posiso_enum import move_isomers, canon, z
RDLogger.DisableLog('rdApp.*')
ROOT = r'C:\Users\adity\Downloads\Enveda'
HB = os.path.join(ROOT, 'work', 'hardbench')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
FRAG = os.path.join(ROOT, 'analysis', 'hardbench', 'vendor', 'frag_rescore.py')
_F = {}

def _init():
    from rdkit import RDLogger as L
    L.DisableLog('rdApp.*')
    sys.path.insert(0, os.path.dirname(FRAG))
    import frag_rescore as m
    _F['m'] = m
    try:
        m.warmup()
    except Exception:
        pass

def job(a):
    mid, spectra, cands, ti = a
    m = _F['m']
    out = {}
    for cfg_name, cfg in (('lite', None), ('base', m.BASELINE_CFG)):
        try:
            s = m.score_molecule(spectra, cands, cfg=cfg, cache={})
        except Exception:
            s = [None] * len(cands)
        out[cfg_name] = s
    return mid, out

def rank_of(s, ti):
    s = np.array([np.nan if x is None else x for x in s], float)
    if not np.isfinite(s[ti]):
        return None, 0
    t = s[ti]
    return 1 + int((s > t).sum() + np.sum(np.delete(s, ti) == t)), int(len(s))

if __name__ == '__main__':
    D3 = pd.read_json(os.path.join(OUT, 'posiso_stage3.json'))
    D3 = D3[D3.reach3].reset_index(drop=True)
    print('reached molecules', len(D3))
    B = pd.read_parquet(os.path.join(HB, 'bench_hard.parquet'))
    SP = pd.read_parquet(os.path.join(HB, 'bench_hard_spectra.parquet'))
    spec_by = {}
    for mid, g in SP.groupby('mid', sort=False):
        spec_by[mid] = [dict(mz=np.asarray(x, float), it=np.asarray(y, float), adduct=ad, prec=float(pr),
                             mode=1 if mo == 'positive' else -1)
                        for x, y, ad, pr, mo in zip(g.mz.values, g.it.values, g.adduct.values,
                                                    g.prec.values, g['mode'].values)]
    jobs, meta = [], []
    for k, r in D3.iterrows():
        mid = r['mid']
        g = B[B.mid == mid].reset_index(drop=True)
        ti = int(np.where(g.is_truth.values == 1)[0][0])
        tcan = canon(g.smiles.values[ti])[1]
        listed = {canon(x)[1] for x in g.smiles.values}; listed.discard(None)
        top3 = list(r['top3'])
        iso = set()
        for sm in top3:
            iso |= move_isomers(sm)
        iso -= listed
        iso.discard(tcan)
        sib = [tcan] + sorted(iso)
        aug = [tcan] + sorted(iso) + [x for x in top3 if canon(x)[1] != tcan]
        cands = aug
        jobs.append((mid, spec_by.get(mid, []), cands, 0))
        meta.append(dict(mid=mid, stratum=r['stratum'], in_cap=bool(r['in_cap']),
                         n_sib=len(sib), n_aug=len(cands)))
    print('jobs', len(jobs), flush=True)
    t0 = time.time()
    res = {}
    with Pool(7, initializer=_init) as p:
        for i, (mid, o) in enumerate(p.imap_unordered(job, jobs, chunksize=4)):
            res[mid] = o
            if (i + 1) % 40 == 0:
                print('scored', i + 1, f'{time.time()-t0:.0f}s', flush=True)
    rows = []
    for mt in meta:
        o = res.get(mt['mid'])
        if o is None:
            continue
        for cfg in ('lite', 'base'):
            s = o[cfg]
            # index layout: 0 truth, 1..n_sib-1 isomers, then top3 originals
            n_sib = mt['n_sib']
            ib = s[:n_sib]
            ra, na = rank_of(ib, 0)
            rf, nf = rank_of(s, 0)
            rows.append(dict(mid=mt['mid'], stratum=mt['stratum'], in_cap=mt['in_cap'],
                             cfg=cfg, n_sib=mt['n_sib'], n_aug=mt['n_aug'],
                             rank_sib=ra, n_sib_scored=na, rank_aug=rf, n_aug_scored=nf))
    F = pd.DataFrame(rows)
    F.to_json(os.path.join(OUT, 'posiso_stage4.json'), orient='records')
    for cfg in ('lite', 'base'):
        sub = F[F.cfg == cfg]
        print('== cfg', cfg, 'n', len(sub))
        print('  rank_sib: top1', round(100 * (sub.rank_sib == 1).mean(), 2),
              'top3', round(100 * (sub.rank_sib <= 3).mean(), 2),
              'median', sub.rank_sib.median())
        print('  rank_aug: top1', round(100 * (sub.rank_aug == 1).mean(), 2),
              'top3', round(100 * (sub.rank_aug <= 3).mean(), 2),
              'median', sub.rank_aug.median())
        for st in ('np', 'tims'):
            ss = sub[sub.stratum == st]
            if len(ss):
                print('   ', st, 'n', len(ss), 'sib top1', round(100 * (ss.rank_sib == 1).mean(), 2),
                      'aug top1', round(100 * (ss.rank_aug == 1).mean(), 2),
                      'aug top3', round(100 * (ss.rank_aug <= 3).mean(), 2))
    print('done', f'{time.time()-t0:.0f}s')

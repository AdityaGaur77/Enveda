"""Cross-check of big_posiso on isobench (same-formula-only lists; leak-free by construction).

work/isobench/bench.json: 1475 truths, each with ~31 same-formula rivals ordered by documentation prior.
Intervention: delete the truth, take the top-3 of the remaining list, enumerate single-substituent moves,
measure reach; then score truth + new isomers + top-3 with untrained frag_rescore (cfg=None) and get the
truth's rank. This is the purest class-3 shape: the list holds ONLY the truth's formula.
"""
import os, json, sys, time
import numpy as np
import pandas as pd
from multiprocessing import Pool
from rdkit import RDLogger
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from big_posiso_enum import move_isomers, canon
RDLogger.DisableLog('rdApp.*')
ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
FRAG = os.path.join(ROOT, 'analysis', 'hardbench', 'vendor', 'frag_rescore.py')
J = json.load(open(os.path.join(ROOT, 'work', 'isobench', 'bench.json')))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 0
_F = {}

def _init():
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
    try:
        s = m.score_molecule(spectra, cands, cfg=None, cache={})
    except Exception:
        s = [None] * len(cands)
    return mid, s

def rank_of(s, ti=0):
    s = np.array([np.nan if x is None else float(x) for x in s], float)
    if not np.isfinite(s[ti]):
        return None
    t = s[ti]
    return 1 + int((s > t).sum() + np.sum(np.delete(s, ti) == t))

if __name__ == '__main__':
    rows, jobs = [], []
    t0 = time.time()
    sel = J[:N] if N else J
    for m in sel:
        tr = [i for i, c in enumerate(m['cands']) if c.get('truth')]
        if not tr:
            continue
        ti = tr[0]
        tcan = canon(m['truth_smiles'])[1]
        cands = [c for c in m['cands'] if not c.get('truth')]
        listed = {canon(c['smiles'])[1] for c in cands}; listed.discard(None)
        top = [c['smiles'] for c in cands[:3]]
        u_all = set()
        for sm in top:
            u_all |= move_isomers(sm)
        reach1 = bool(top) and tcan in move_isomers(top[0])
        reach3 = bool(tcan in u_all)
        u = u_all - listed
        u.discard(tcan)
        rows.append(dict(mid=m['mid'], lib=m['lib'], n_cands=len(cands),
                         reach1=bool(reach1), reach3=bool(reach3),
                         decoys=len(u)))
        spectra = [dict(mz=np.asarray(s['mz'], float), it=np.asarray(s['it'], float), adduct=s['adduct'],
                        prec=float(s['prec']), mode=1 if s['mode'] == 'positive' else -1) for s in m['spectra']]
        aug = [tcan] + sorted(u) + [x for x in top if canon(x)[1] != tcan]
        jobs.append((m['mid'], spectra, aug, 0, len(u)))
    D = pd.DataFrame(rows)
    print('mols', len(D), 'reach1', round(100 * D.reach1.mean(), 2), 'reach3', round(100 * D.reach3.mean(), 2),
          'decoys med', D.decoys.median(), f'{time.time()-t0:.0f}s', flush=True)
    D.to_json(os.path.join(OUT, 'posiso_iso_reach.json'), orient='records')
    res = {}
    with Pool(7, initializer=_init) as p:
        for mid, s in p.imap_unordered(job, [(a[0], a[1], a[2], a[3]) for a in jobs], chunksize=8):
            res[mid] = s
    out = []
    for a in jobs:
        s = res.get(a[0])
        if s is None:
            continue
        ns = a[4]
        out.append(dict(mid=a[0], n_sib=ns + 1, rank_sib=rank_of(s[:ns + 1]),
                        rank_aug=rank_of(s)))
    A = pd.DataFrame(out).merge(D, on='mid')
    A.to_json(os.path.join(OUT, 'posiso_iso_stage4.json'), orient='records')
    R = A[A.reach3]
    print('reached n', len(R))
    print('rank_sib top1', round(100 * (R.rank_sib == 1).mean(), 2), 'top3', round(100 * (R.rank_sib <= 3).mean(), 2),
          'median', R.rank_sib.median())
    print('rank_aug top1', round(100 * (R.rank_aug == 1).mean(), 2), 'top3', round(100 * (R.rank_aug <= 3).mean(), 2),
          'median', R.rank_aug.median())
    print('done', f'{time.time()-t0:.0f}s')

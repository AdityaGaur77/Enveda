"""Score the isomer bench (work/isobench/bench.json) with training-free scorers and report MRR per library.

Scorers: pop (documentation prior only), metfrag_base (frag_rescore BASELINE_CFG), metfrag (frag_rescore defaults =
forum-improved). Fusions: z(pop) + w z(metfrag). MRR uses pessimistic ties (as panel_nap.py rr). Scores are cached in
work/isobench/scores_<name>.json so slower scorers (GLACIER) can be added later and fused here.

python analysis/isobench/eval_bench.py [--procs 7]
"""
import argparse
import importlib.util
import json
import os
import time
from multiprocessing import Pool

import numpy as np

ROOT = r'C:/Users/adity/Downloads/Enveda'
B = f'{ROOT}/work/isobench'
FRAG = f'{ROOT}/ref_notebooks/pub_huseyinemreaksoy_casmi26-v4n-fusion-pubchem-on-public-0-421/embed/frag_rescore.py'
_F = {}


def _init():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    spec = importlib.util.spec_from_file_location('frag_rescore', FRAG)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    _F['m'] = m


def _spectra(mol):
    out = []
    for s in mol['spectra']:
        out.append(dict(mz=np.asarray(s['mz'], float), it=np.asarray(s['it'], float), adduct=s['adduct'],
                        prec=float(s['prec']), mode=1 if s['mode'] == 'positive' else -1))
    return out


def frag_job(mol):
    m = _F['m']
    sm = [c['smiles'] for c in mol['cands']]
    sp = _spectra(mol)
    try:
        base = m.score_molecule(sp, sm, cfg=m.BASELINE_CFG, cache={})
        new = m.score_molecule(sp, sm, cfg=None, cache={})
    except Exception:
        base = new = [None] * len(sm)
    return mol['mid'], dict(metfrag_base=dict(zip(sm, base)), metfrag=dict(zip(sm, new)))


def z(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    sd = v[ok].std(ddof=1)
    o = (v - v[ok].mean()) / sd if sd > 0 else np.zeros_like(v)
    o[~ok] = 0
    return o


def rr(s, ti):
    s = np.nan_to_num(np.asarray(s, float), nan=-1e9); t = s[ti]
    return 1 / (1 + int((s > t).sum() + (s[np.arange(len(s)) != ti] == t).sum()))


def load_scores():
    S = {}
    for f in os.listdir(B):
        if f.startswith('scores_') and f.endswith('.json'):
            S.update(json.load(open(f'{B}/{f}')))   # {scorer: {mid: {smiles: score}}}
    return S


def vec(S, name, m):
    d = S.get(name, {}).get(m['mid'], {}) or {}
    return np.array([np.nan if d.get(c['smiles']) is None else d[c['smiles']] for c in m['cands']], float)


def report(mols, S, fusions):
    libs = sorted({m['lib'] for m in mols})
    names = ['pop'] + sorted(S) + [n for n, _ in fusions]
    fz = dict(fusions)
    print(f"{'scorer':30s}" + ''.join(f'{l[:9]:>10s}' for l in libs) + f"{'ALL':>8s}")
    for name in names:
        row, allr = [], []
        for lib in libs:
            rs = []
            for m in mols:
                if m['lib'] != lib or len(m['cands']) < 2:
                    continue
                ti = next(i for i, c in enumerate(m['cands']) if c['truth'])
                pop = np.array([c['pop'] for c in m['cands']], float)
                if name == 'pop':
                    sc = np.nan_to_num(pop, nan=np.nanmin(pop) if np.isfinite(pop).any() else 0.0)
                elif name in S:
                    sc = vec(S, name, m)
                else:
                    sc = fz[name](z(pop), {n: z(vec(S, n, m)) for n in S})
                rs.append(rr(sc, ti))
            row.append(np.mean(rs)); allr += rs
        print(f'{name:30s}' + ''.join(f'{x:10.4f}' for x in row) + f'{np.mean(allr):8.4f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=7)
    a = ap.parse_args()
    t0 = time.time()
    mols = json.load(open(f'{B}/bench.json'))
    if not os.path.exists(f'{B}/scores_metfrag.json'):
        with Pool(a.procs, initializer=_init) as P:
            res = dict(P.imap_unordered(frag_job, mols, chunksize=2))
        out = {'metfrag_base': {k: v['metfrag_base'] for k, v in res.items()},
               'metfrag': {k: v['metfrag'] for k, v in res.items()}}
        json.dump(out, open(f'{B}/scores_metfrag.json', 'w'))
        print('metfrag scored', len(res), f'{time.time() - t0:.0f}s', flush=True)
    S = load_scores()
    fus = [(f'pop+{w}*metfrag', (lambda w: lambda P, Z: P + w * Z['metfrag'])(w)) for w in (0.5, 1.0, 2.0)]
    if 'glacier' in S:
        fus += [(f'pop+{w}*glacier', (lambda w: lambda P, Z: P + w * Z['glacier'])(w)) for w in (1.0, 2.0)]
        fus += [('pop+glacier+0.5*metfrag', lambda P, Z: P + Z['glacier'] + 0.5 * Z['metfrag'])]
    report(mols, S, fus)


if __name__ == '__main__':
    main()

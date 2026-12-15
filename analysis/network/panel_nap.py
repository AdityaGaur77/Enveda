"""Test-set molecular network (NAP-style) check on the 248-molecule Enveda panel (2026-10-18).

1. Network: one [M+H]+ spectrum per molecule (most peaks), sqrt intensities, top 60 peaks; modified cosine (direct or
   precursor-shifted matches, 0.01 Da, greedy). Enrichment: share of pairs whose truths have Tanimoto (Morgan r2 2048)
   > 0.5, random pairs vs spectral neighbours.
2. Rerank: base = config-R panel fusion z(FP) + 1.25 z(GLACIER ens); NAP score of a candidate = sum over neighbours
   (modcos > th) of modcos x Tanimoto to the neighbour's PREDICTED top-3 (softmax of its base scores); fused =
   base + beta z(NAP). Oracle: neighbour truth instead of its prediction.
Results 2026-10-18: random 0.4% vs modcos > 0.6 37% / > 0.7 43% / > 0.8 59%; th 0.6 beta 1: all 0.572 -> 0.594,
molecules with neighbours 0.556 -> 0.599 (oracle 0.617); beta 2 hurts.

python analysis/network/panel_nap.py
"""
import itertools
import json

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog('rdApp.*')
ROOT = r'C:/Users/adity/Downloads/Enveda'


def prep(mz, it, prec):
    mz = np.asarray(mz, float); it = np.asarray(it, float); k = (mz < prec - 0.5) & (it > 0)
    mz, it = mz[k], it[k]
    if len(it) > 60:
        o = np.argsort(it)[-60:]; mz, it = mz[o], it[o]
    it = np.sqrt(it); it = it / (np.linalg.norm(it) + 1e-12); o = np.argsort(mz)
    return mz[o], it[o]


def modcos(a, b, tol=0.01):
    (m1, i1, p1), (m2, i2, p2) = a, b
    d = p1 - p2
    cand = [(i1[x] * i2[y], x, y) for x in range(len(m1)) for y in range(len(m2))
            if abs(m1[x] - m2[y]) <= tol or abs(m1[x] - m2[y] - d) <= tol]
    cand.sort(reverse=True)
    ux, uy, s = set(), set(), 0.0
    for v, x, y in cand:
        if x in ux or y in uy:
            continue
        ux.add(x); uy.add(y); s += v
    return s


def z(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    sd = v[ok].std(ddof=1)
    o = (v - v[ok].mean()) / sd if sd > 0 else np.zeros_like(v)
    o[~ok] = 0
    return o


def rr(s, ti):
    s = np.asarray(s, float); t = s[ti]
    return 1 / (1 + int((s > t).sum() + (s[np.arange(len(s)) != ti] == t).sum()))


def fpr(s):
    m = Chem.MolFromSmiles(s)
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m is not None else None


def main():
    panel = json.load(open(f'{ROOT}/work/glacier_ft_data2/panel_eval.json'))
    gl = json.load(open(f'{ROOT}/work/fiora/panel_glacier.json'))
    mols = []
    for m in panel:
        sp = [s for s in m['spectra'] if s['adduct'] == '[M+H]+']
        if not sp or fpr(m['truth_smiles']) is None:
            continue
        s = max(sp, key=lambda s: len(s['mz']))
        mz, it = prep(s['mz'], s['it'], float(s['prec']))
        if len(mz) >= 3:
            mols.append((m, (mz, it, float(s['prec'])), fpr(m['truth_smiles'])))
    n = len(mols)
    S = np.zeros((n, n)); T = np.zeros((n, n))
    for i, j in itertools.combinations(range(n), 2):
        S[i, j] = S[j, i] = modcos(mols[i][1], mols[j][1])
        T[i, j] = T[j, i] = DataStructs.TanimotoSimilarity(mols[i][2], mols[j][2])
    iu = np.triu_indices(n, 1)
    print('molecules', n, '| random P(Tanimoto>0.5)', round(float((T[iu] > 0.5).mean()), 3))
    for th in (0.5, 0.6, 0.7, 0.8):
        k = S[iu] > th
        print(f'modcos > {th}: pairs {int(k.sum())} | P(Tanimoto>0.5) {(T[iu][k] > 0.5).mean():.2f} | '
              f'molecules with a neighbour {int(((S > th).sum(1) > 0).sum())}')
    D = {}
    for i, (m, _, tfp) in enumerate(mols):
        cs = [c for c in m['cands'] if fpr(c['smiles']) is not None]
        if len(cs) < 2 or not any(c['truth'] for c in cs):
            continue
        sm = [c['smiles'] for c in cs]
        g = np.nanmean(np.vstack([[gl[t].get(m['mid'], {}).get(s, np.nan) for s in sm] for t in ('stock', 'ft2')]), 0)
        D[i] = dict(fps=[fpr(s) for s in sm], ti=[k for k, c in enumerate(cs) if c['truth']][0], tfp=tfp,
                    base=z(np.array([c['fp'] for c in cs], float)) + 1.25 * z(g))
    print('base MRR', round(np.mean([rr(v['base'], v['ti']) for v in D.values()]), 4))
    for th in (0.5, 0.6, 0.7):
        for beta in (0.5, 1.0, 2.0):
            for oracle in (False, True):
                res = {}
                for i, v in D.items():
                    nap = np.zeros(len(v['fps']))
                    for j in np.where(S[i] > th)[0]:
                        if j not in D:
                            continue
                        if oracle:
                            refs = [(D[j]['tfp'], 1.0)]
                        else:
                            sc = D[j]['base']; o = np.argsort(-sc)[:3]; p = np.exp(sc[o] - sc[o].max()); p /= p.sum()
                            refs = [(D[j]['fps'][q], pq) for q, pq in zip(o, p)]
                        for k, f in enumerate(v['fps']):
                            nap[k] += S[i, j] * sum(pq * DataStructs.TanimotoSimilarity(f, rf) for rf, pq in refs)
                    res[i] = rr(v['base'] + beta * z(nap), v['ti']) if nap.any() else rr(v['base'], v['ti'])
                print(f'th {th} beta {beta} oracle {oracle}: MRR {np.mean(list(res.values())):.4f}')


if __name__ == '__main__':
    main()

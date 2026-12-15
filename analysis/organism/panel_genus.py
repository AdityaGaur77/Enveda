"""Test-set organism co-occurrence prior on the 248-molecule Enveda panel (2026-10-24).

Idea: the hidden test molecules come from a limited set of Enveda plant extracts. Molecules we identify confidently
reveal the producing genera / families (LOTUS links, natural-product knowledge table); candidates of the uncertain
molecules that LOTUS links to the same taxa get a bonus.
1. Concentration: share of panel truths with a LOTUS link; how many panel truths share a genus / family with another
   panel truth vs random LOTUS structures.
2. Rerank: base = z(FP) + 1.25 z(GLACIER ens) (as panel_nap.py). Taxon weights from the OTHER panel molecules
   (leave-one-out): 'oracle' = their truths, 'pred' = their base top-1 (only if its margin is confident).
   bonus(c) = log1p(sum over taxa of c of weight(taxon)); fused = base + beta z(bonus).

python analysis/organism/panel_genus.py
"""
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi

RDLogger.DisableLog('rdApp.*')
ROOT = r'C:/Users/adity/Downloads/Enveda'


def ik14(s):
    try:
        m = Chem.MolFromSmiles(s)
        return inchi.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:
        return None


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


def main():
    lot = pd.read_parquet(f'{ROOT}/work/organism/lotus_structure_genus.parquet')
    G = defaultdict(set); F = defaultdict(set)
    for k, f, g in zip(lot.ik14, lot.family, lot.genus):
        if isinstance(g, str): G[k].add(g)
        if isinstance(f, str): F[k].add(f)
    panel = json.load(open(f'{ROOT}/work/glacier_ft_data2/panel_eval.json'))
    gl = json.load(open(f'{ROOT}/work/fiora/panel_glacier.json'))
    D = {}
    for m in panel:
        cs = [c for c in m['cands'] if ik14(c['smiles'])]
        ti = [i for i, c in enumerate(cs) if c['truth']]
        if len(cs) < 2 or not ti:
            continue
        sm = [c['smiles'] for c in cs]
        g = np.nanmean(np.vstack([[gl[t].get(m['mid'], {}).get(s, np.nan) for s in sm] for t in ('stock', 'ft2')]), 0)
        base = z(np.array([c['fp'] for c in cs], float)) + 1.25 * z(g)
        D[m['mid']] = dict(keys=[ik14(s) for s in sm], ti=ti[0], base=base)
    mids = list(D)
    tk = {m: D[m]['keys'][D[m]['ti']] for m in mids}
    n = len(mids)
    print('panel molecules', n, '| truths with a LOTUS genus', sum(bool(G[tk[m]]) for m in mids),
          '| with a family', sum(bool(F[tk[m]]) for m in mids))
    for name, T in (('genus', G), ('family', F)):
        cnt = Counter(t for m in mids for t in T[tk[m]])
        shared = sum(any(cnt[t] >= 2 for t in T[tk[m]]) for m in mids)
        print(f'{name}: distinct {len(cnt)} | top {cnt.most_common(8)} | truths sharing a {name} with another truth {shared}')
        rng = np.random.default_rng(0); keys = list(T)       # random baseline: same number of random LOTUS structures
        rs = []
        for _ in range(20):
            samp = [keys[i] for i in rng.choice(len(keys), n, replace=False)]
            c2 = Counter(t for k in samp for t in T[k])
            rs.append(sum(any(c2[t] >= 2 for t in T[k]) for k in samp))
        print(f'  random LOTUS structures sharing a {name}: {np.mean(rs):.1f} (of {n})')
    print('base MRR', round(np.mean([rr(D[m]['base'], D[m]['ti']) for m in mids]), 4))
    # controls: no test-specific information. (a) bonus = log1p(number of genera LOTUS links to the candidate);
    # (b) taxon weights from 244 RANDOM LOTUS structures instead of the panel molecules.
    rng = np.random.default_rng(1); allk = list(G)
    rand_src = [allk[i] for i in rng.choice(len(allk), len(mids), replace=False)]
    for name, T in (('genus', G), ('family', F)):
        wr = Counter(t for k in rand_src for t in T[k])
        for beta in (0.5, 1.0):
            ra, rb = [], []
            for m in mids:
                ba = np.array([np.log1p(len(T[k])) for k in D[m]['keys']])
                bb = np.array([np.log1p(sum(wr[t] for t in T[k])) for k in D[m]['keys']])
                ra.append(rr(D[m]['base'] + beta * z(ba), D[m]['ti']) if ba.any() else rr(D[m]['base'], D[m]['ti']))
                rb.append(rr(D[m]['base'] + beta * z(bb), D[m]['ti']) if bb.any() else rr(D[m]['base'], D[m]['ti']))
            print(f'CONTROL {name} beta {beta}: n-taxa only MRR {np.mean(ra):.4f} | random-source weights MRR {np.mean(rb):.4f}')
        print(f'  share of candidates with a LOTUS {name} link: truths '
              f'{np.mean([bool(T[tk[m]]) for m in mids]):.2f} | other candidates '
              f'{np.mean([bool(T[k]) for m in mids for i, k in enumerate(D[m]["keys"]) if i != D[m]["ti"]]):.2f}')
    for name, T in (('genus', G), ('family', F)):
        for mode in ('oracle', 'pred'):
            src = {}
            for m in mids:
                b = D[m]['base']
                if mode == 'oracle':
                    src[m] = tk[m]
                else:
                    o = np.argsort(-b)
                    if len(o) > 1 and b[o[0]] - b[o[1]] > 1.0:   # confident top-1 only
                        src[m] = D[m]['keys'][o[0]]
            for beta in (0.25, 0.5, 1.0):
                res = []
                for m in mids:
                    w = Counter(t for m2, k in src.items() if m2 != m for t in T[k])   # leave-one-out
                    bon = np.array([np.log1p(sum(w[t] for t in T[k])) for k in D[m]['keys']])
                    res.append(rr(D[m]['base'] + beta * z(bon), D[m]['ti']) if bon.any() else rr(D[m]['base'], D[m]['ti']))
                print(f'{name} {mode} (sources {len(src)}) beta {beta}: MRR {np.mean(res):.4f}')


if __name__ == '__main__':
    main()

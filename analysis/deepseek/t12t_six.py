"""T12_TAIL: six-scorer context (ICE/GL + 4 neural) from brsig feature pickles.

Context = br_sig 'six': fused = .25 z(ice) + .25 z(gl) + .22 z(v10) + .10 z(v9) + .10 z(cp) + .08 z(v11)
(.34/.26/.14/.14/.12 with only one of ICE/GL), z over the window, unscored -> NaN -> 0 contribution.
Window = brsig's fused-top candidates for that mid (22 rows, deduped metric keys upstream).
"""
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

import n1_leakfree as N

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / 'analysis/deepseek/work'
MODELS = N.MODELS
LAM6 = dict(ice=.25, gl=.25, v10=.22, v9=.10, cp=.10, v11=.08)
LAM5 = dict(v10=.14, v9=.14, cp=.12, v11=.12)


def load_six():
    ice = pickle.load(open(W / 'brsig_feats_ice.pkl', 'rb'))
    gl = pickle.load(open(W / 'brsig_feats_gl.pkl', 'rb'))
    clean_df = pd.read_parquet(W / 'r5_clean150.parquet')
    clean = set(clean_df.key.astype(str))
    truth = dict(zip(clean_df.key.astype(str), clean_df.truth_skey.astype(str)))
    rows = {str(r['qk']): r for r in pd.read_pickle(W / 'r5_scores_300.pkl')['rows'] if str(r['qk']) in clean}
    rows.update({str(r['qk']): r for r in pd.read_pickle(W / 'r5_scores_1000.pkl')['rows'] if str(r['qk']) in clean})
    out = []
    for qk in sorted(clean):
        if qk not in ice or qk not in gl:
            continue
        r = rows[qk]
        smi2key = {str(s): str(k) for s, k in zip(r['smiles'], r['keys'])}
        smi2raw = {str(s): {m: float(np.asarray(r[m], float)[i]) for m in MODELS}
                   for i, s in enumerate(r['smiles']) if np.isfinite(np.asarray(r['v10'], float)[i])}
        cands = [s for s in ice[qk] if s in smi2raw and float(np.asarray(r['v10'], float)[list(r['smiles']).index(s)]) == float(np.asarray(r['v10'], float)[list(r['smiles']).index(s)])]
        # dedupe by metric key, keep order
        seen, keep = set(), []
        for s in ice[qk]:
            if s not in smi2raw:
                continue
            k = smi2key[s]
            if k in seen:
                continue
            seen.add(k)
            keep.append(s)
        cands = keep
        if len(cands) < 3:
            continue
        has_i = any(ice[qk][s].get('ice') is not None for s in cands)
        has_g = any(gl[qk][s].get('gl') is not None for s in cands)
        out.append(dict(qk=qk, S=cands, keys=[smi2key[s] for s in cands],
                        truth=truth[qk], ice=ice[qk], gl=gl[qk], raw=smi2raw, has_i=has_i, has_g=has_g))
    return out


def zz(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.full(len(v), np.nan)
    mu, sd = np.nanmean(v[ok]), np.nanstd(v[ok])
    if sd < 1e-9:
        return np.where(ok, 0.0, np.nan)
    return np.where(ok, (v - mu) / sd, np.nan)


def six_order(d):
    S = d['S']
    cols, lams = [], []
    if d['has_i']:
        cols.append(np.array([d['ice'][s].get('ice') if d['ice'][s].get('ice') is not None else np.nan for s in S], float))
        lams.append('ice')
    if d['has_g']:
        cols.append(np.array([d['gl'][s].get('gl') if d['gl'][s].get('gl') is not None else np.nan for s in S], float))
        lams.append('gl')
    for m in MODELS:
        cols.append(np.array([d['raw'][s][m] for s in S], float))
        lams.append(m)
    Z = [zz(c) for c in cols]
    if len(lams) == 6:
        w = [LAM6[k] for k in lams]
    else:
        w = [.34] + [.26] + [LAM5[k] for k in lams[1:]] if len(lams) == 5 else [.48, .22, .16, .14]
    fused = np.zeros(len(S))
    for wi, z in zip(w, Z):
        fused += wi * np.nan_to_num(z, nan=0.0)
    o = np.argsort(-fused, kind='stable')
    return o, fused, Z, lams


def main():
    D = load_six()
    print('lists with six context', len(D), 'both ice+gl', sum(d['has_i'] and d['has_g'] for d in D),
          'only gl', sum(d['has_g'] and not d['has_i'] for d in D))
    ranks = []
    for d in D:
        o, fused, Z, lams = six_order(d)
        keys = [d['keys'][i] for i in o]
        t = keys.index(d['truth']) + 1 if d['truth'] in keys else 0
        d['o'] = o; d['fused'] = fused; d['Z'] = Z; d['lams'] = lams; d['t'] = t; d['order_keys'] = keys
        d['mrr'] = 1.0 / t if t else 0.0
        ranks.append(t)
    from collections import Counter
    print('six-context truth ranks', dict(sorted(Counter(ranks).items())))
    print('top1 share among truth-in', round(sum(1 for t in ranks if t == 1) / max(1, sum(1 for t in ranks if t)), 3),
          'mrr', round(float(np.mean([1.0 / t if t else 0 for t in ranks])), 4))
    pickle.dump(D, open(W / 't12t_six.pkl', 'wb'))


if __name__ == '__main__':
    main()

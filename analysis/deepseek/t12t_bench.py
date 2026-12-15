"""T12_TAIL shared bench: r5-clean 116 lists, deployment-faithful order, window z.

Loader mirrors n1_leakfree.load_lists but keeps san and pop per candidate and returns
window z (the cell-41 _c2_z over the 25-row list) so a tail rule can be applied exactly
as it would run inside cell 41.
"""
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

import n1_leakfree as N

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / 'analysis/deepseek/work'
MODELS = N.MODELS
LAM = N.LAM


def half(qk):
    return int(hashlib.md5(qk.encode()).hexdigest(), 16) % 2


def load(order='nnpop', lam=0.25):
    c41 = N.load_c41()
    clean_df = pd.read_parquet(W / 'r5_clean150.parquet')
    clean = set(clean_df.key.astype(str))
    hold = set((ROOT / 'research/r1213/ft/hold_keys.txt').read_text().split())
    assert clean <= hold
    truth = dict(zip(clean_df.key.astype(str), clean_df.truth_skey.astype(str)))
    rows = {str(r['qk']): r for r in pd.read_pickle(W / 'r5_scores_300.pkl')['rows'] if str(r['qk']) in clean}
    rows.update({str(r['qk']): r for r in pd.read_pickle(W / 'r5_scores_1000.pkl')['rows'] if str(r['qk']) in clean})
    assert set(rows) == clean
    pop_df = pd.read_parquet(W / 'r5_pool_cands2_all.parquet', columns=['qk', 'skey', 'pop'])
    pop_df = pop_df[pop_df.qk.astype(str).isin(clean)]
    pop = {(str(a), str(b)): float(c) for a, b, c in zip(pop_df.qk, pop_df.skey, pop_df['pop'])}
    sp = pd.read_parquet(W / 'r5_spectra.parquet')
    sp = sp[sp.key.astype(str).isin(clean)].copy()
    sp['key'] = sp.key.astype(str)
    spectra = {qk: g.copy() for qk, g in sp.groupby('key')}
    formula, metric_key = c41['_c2_chem']()
    out = []
    for qk in sorted(rows):
        r = rows[qk]
        if len(r['keys']) < 2 or qk not in spectra:
            continue
        assert all(np.isfinite(np.asarray(r[m], float)).all() for m in MODELS), qk
        nn = sum(LAM[m] * N.z(r[m]) for m in MODELS)
        pv = np.array([pop.get((qk, str(k)), np.nan) for k in r['keys']], float)
        pv = np.where(np.isfinite(pv), pv, np.nanmin(pv) if np.isfinite(pv).any() else 0.0)
        zp = N.z(pv)
        san = N.z(r['san'])
        base = nn + lam * zp if order == 'nnpop' else san
        order_idx = np.argsort(-base, kind='stable')[:25]
        keys = [str(r['keys'][i]) for i in order_idx]
        if len(set(keys)) != len(keys):
            # metric-key duplicates inside the window: keep the first occurrence only
            seen, keep = set(), []
            for i in order_idx:
                k = str(r['keys'][i])
                if k in seen:
                    continue
                seen.add(k)
                keep.append(i)
            order_idx = np.array(keep)
            keys = [str(r['keys'][i]) for i in order_idx]
        g = spectra[qk]
        pol = set(g.pol.astype(str).str.lower())
        out.append(dict(
            qk=qk, h=half(qk), keys=keys, S=[str(r['smiles'][i]) for i in order_idx],
            raw={m: {str(r['smiles'][i]): float(np.asarray(r[m], float)[i]) for i in order_idx} for m in MODELS},
            pooolz={m: np.array([float(np.asarray(N.z(r[m]), float)[i]) for i in order_idx]) for m in MODELS},
            base=np.array([float(base[i]) for i in order_idx]),
            san={str(r['smiles'][i]): float(np.asarray(r['san'], float)[i]) for i in order_idx},
            pop={str(r['keys'][i]): float(pv[i]) for i in order_idx},
            t=(keys.index(truth[qk]) + 1) if truth[qk] in keys else 0,
            weak=bool(pol <= {'positive', 'pos', '+'}),
            has_mh=bool(g.adduct.astype(str).eq('[M+H]+').any()),
            formula=[formula(s) for s in [str(r['smiles'][i]) for i in order_idx]],
            metric=[metric_key(s) for s in [str(r['smiles'][i]) for i in order_idx]],
            c41=c41))
    assert len(out) == 116, len(out)
    return out


def zw(d, order=None):
    """window z per model over the current list order (cell _c2_z semantics)."""
    S = d['S'] if order is None else order
    Z = {}
    for m in MODELS:
        zz = d['c41']['_c2_z'](S, d['raw'][m])
        Z[m] = np.array([zz[s] for s in S], float)
    return Z


def truthrank(keys, truth):
    return keys.index(truth) + 1 if truth in keys else 0


def rr(t):
    return 1.0 / t if 1 <= t <= 25 else 0.0


def perm_delta(d, order, truth):
    """order = permutation of the smiles list; returns (delta, t_before, t_after)."""
    t0 = d['t']
    keys2 = [d['keys'][d['S'].index(s)] for s in order]
    t1 = truthrank(keys2, truth)
    return rr(t1) - rr(t0), t0, t1


def reorder(d, order):
    e = dict(d)
    e['S'] = list(order)
    e['keys'] = [d['keys'][d['S'].index(s)] for s in order]
    e['formula'] = [d['formula'][d['S'].index(s)] for s in order]
    e['metric'] = [d['metric'][d['S'].index(s)] for s in order]
    e['t'] = d['t'] and (e['keys'].index(d['keys'][d['t'] - 1]) + 1)
    return e

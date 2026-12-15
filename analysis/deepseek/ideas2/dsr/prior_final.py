"""Tie-aware, leak-free evaluation of the corpus positional prior.

Protocol (same as analysis/outside/codex4_eval.py and an_gold):
  score = z(-final_rank) + w * z(prior3), per molecule
  w chosen on the md5 fit half, one number reported on the test half
  MRR@25 and top-1 rate are expectations under a uniform random tie-break
  (repeated with 9 fixed seeds; ties in final_rank are real, 2636 duplicate ranks)
"""
import sys, os, glob, math, pickle
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

sys.stdout.reconfigure(encoding='utf-8')
RDLogger.DisableLog('rdApp.*')
W = 'analysis/deepseek/ideas2/dsr/work'
RNG = np.random.default_rng(11)
GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
REPS = 9


def atom_envs(mol, radius=3):
    bi = {}
    rdMolDescriptors.GetMorganFingerprint(mol, radius=radius, bitInfo=bi)
    return {a: bit for bit, lst in bi.items() for (a, rad) in lst if rad == radius}


_cache = {}


def envs(s):
    if s not in _cache:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        _cache[s] = atom_envs(m) if m is not None else {}
    return _cache[s]


def md5half(mid):
    import hashlib
    return int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2


def load():
    rows = []
    for d in sorted(glob.glob('work/out_v69-fair*')):
        f = os.path.join(d, 'rank_rows.parquet')
        if os.path.exists(f):
            x = pd.read_parquet(f)[['mid', 'smiles', 'key', 'final_rank', 'is_truth', 'formula']]
            x['run'] = os.path.basename(d)
            rows.append(x)
    return pd.concat(rows, ignore_index=True)


def add_prior(R, fn):
    with open(os.path.join(W, fn), 'rb') as f:
        df = pickle.load(f)['df'][3]
    out = np.full(len(R), np.nan)
    for mid, g in R.groupby('mid'):
        for idx in g.index:
            e = envs(R.at[idx, 'smiles'])
            if e:
                out[R.index.get_loc(idx)] = float(np.mean([math.log1p(df.get(b, 0)) for b in e.values()]))
    return out


def zscore_by_mid(R, col):
    z = np.full(len(R), np.nan)
    for mid, g in R.groupby('mid'):
        v = g[col].values.astype(float)
        mu, sd = np.nanmean(v), np.nanstd(v)
        z[R.index.get_loc(g.index[0]):R.index.get_loc(g.index[0])] = np.nan
        for idx, val in zip(g.index, v):
            z[R.index.get_loc(idx)] = (val - mu) / (sd if sd > 1e-9 else 1.0)
    return z


def per_mol(sub, w, zp, seed0=0):
    """Return {mid: (rr, top1)} averaged over tie-break seeds."""
    res = {}
    for mid, g in sub.groupby('mid'):
        tr = g[g.is_truth == 1]
        if tr.empty:
            continue
        base = -g.final_rank.astype(float).values + w * g.zp.values
        rrs, t1s = [], []
        for rep in range(REPS):
            rng = np.random.default_rng(seed0 + rep)
            sc = base + rng.normal(0, 1e-7, len(g))
            order = np.argsort(-sc, kind='stable')
            pos = int(np.where(g.is_truth.values[order] == 1)[0][0]) + 1
            rrs.append(1.0 / pos if pos <= 25 else 0.0)
            t1s.append(1.0 if pos == 1 else 0.0)
        res[mid] = (float(np.mean(rrs)), float(np.mean(t1s)))
    return res


def boot(vals, n=10000):
    v = np.asarray(vals, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    bs = np.array([RNG.choice(v, size=len(v), replace=True).mean() for _ in range(n)])
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def summarise(R, tag, idxset=None):
    sub = R if idxset is None else R[R.mid.isin(idxset)]
    a = per_mol(sub, 0.0, R.zp.values)
    b = per_mol(sub, float(R.w_star.iloc[0]), R.zp.values)
    mids = sorted(set(a) & set(b))
    d = [b[m][0] - a[m][0] for m in mids]
    mrr0 = np.mean([a[m][0] for m in mids]); mrr1 = np.mean([b[m][0] for m in mids])
    t0 = np.mean([a[m][1] for m in mids]); t1 = np.mean([b[m][1] for m in mids])
    lo, hi = boot(d)
    print(f'{tag:12s} n={len(mids):3d}  MRR@25 {mrr0:.4f} -> {mrr1:.4f} ({mrr1-mrr0:+.4f})  '
          f'CI [{lo:+.4f},{hi:+.4f}]   top1 {t0:.3f} -> {t1:.3f}')
    return d


def main():
    R = load()
    print('rows', len(R), 'mids', R.mid.nunique())
    R['priorC'] = add_prior(R, 'envdf.pkl')
    R['priorL'] = add_prior(R, 'envdf_clean.pkl')

    iso = pd.read_csv('analysis/deepseek/work/iso75_final.csv')[['mid', 'audit_type']]
    hard75 = set(iso.mid.astype(str))
    # base / hard split by shipped truth rank computed with tie-aware expectation
    tr = R[R.is_truth == 1][['mid', 'final_rank']].drop_duplicates('mid')
    base = set(tr[tr.final_rank == 1].mid.astype(str))
    hard = set(tr[tr.final_rank > 1].mid.astype(str))
    print(f'base-rate (truth rank 1) {len(base)}, hard (truth rank>1) {len(hard)}, audited75 {len(hard75 & hard)}')

    for col, name in [('priorC', 'CONTAMINATED'), ('priorL', 'LEAK-FREE')]:
        R['zp'] = zscore_by_mid(R, col)
        fit = R[R.mid.map(md5half) == 0]
        test = R[R.mid.map(md5half) == 1]
        print(f'\n=== {name} prior')
        # baseline fit MRR for reference
        f0 = np.mean([v[0] for v in per_mol(fit, 0.0, R.zp.values).values()])
        curve = {}
        for w in GRID:
            curve[w] = np.mean([v[0] for v in per_mol(fit, w, R.zp.values).values()])
        best = max(curve, key=curve.get)
        R['w_star'] = best
        print(f'  fit base {f0:.4f}; curve', {k: round(v, 4) for k, v in curve.items()}, f'-> w*={best}')
        print('  --- held-out (md5 test half)')
        summarise(R, 'ALL test', set(test.mid.astype(str)))
        if name == 'LEAK-FREE':
            print('  --- same, stratified')
            for tag, s in [('BASE(rank1)', base), ('HARD(rank>1)', hard),
                           ('AUDITED75', hard75 & hard),
                           ('HARDother', hard - hard75)]:
                summarise(R, tag, s)

    R[['mid', 'run', 'priorC', 'priorL', 'zp']].to_parquet(os.path.join(W, 'prior_cols.parquet'), index=False)


if __name__ == '__main__':
    main()

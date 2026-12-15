"""Corrected evaluation of the corpus environment prior, contaminated vs leak-free.

numbers reported
  base MRR@25 over the 234 judge molecules
  frozen swap rule: swap shipped ranks 1 and 2 when prior(rank2) - prior(rank1) > margin
  exact per-molecule delta MRR, paired bootstrap over molecules
  the same run with a df built after removing every judged structure
"""
import sys, os, glob, math, pickle
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

sys.stdout.reconfigure(encoding='utf-8')
RDLogger.DisableLog('rdApp.*')
W = 'analysis/deepseek/ideas2/dsr/work'
RNG = np.random.default_rng(7)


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


def prior_of(s, df):
    e = envs(s)
    if not e:
        return np.nan
    return float(np.mean([math.log1p(df.get(b, 0)) for b in e.values()]))


def md5half(mid):
    import hashlib
    return int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2


def load_rows():
    rows = []
    for d in sorted(glob.glob('work/out_v69-fair*')):
        f = os.path.join(d, 'rank_rows.parquet')
        if os.path.exists(f):
            rows.append(pd.read_parquet(f)[['mid', 'smiles', 'key', 'final_rank', 'is_truth']])
    return pd.concat(rows, ignore_index=True)


def build_prior(R, df):
    out = np.full(len(R), np.nan)
    for mid, g in R.groupby('mid'):
        for idx in g.index:
            out[R.index.get_loc(idx)] = prior_of(R.at[idx, 'smiles'], df)
    return out


def eval_swap(R, col, margin):
    """Exact: swapping 1<->2 changes the truth's reciprocal rank only for truths at 1 or 2."""
    per = []
    fixes = breaks = 0
    for mid, g in R.groupby('mid'):
        g = g.sort_values('final_rank')
        tr = g[g.is_truth == 1]
        if tr.empty or len(g) < 2:
            per.append(0.0)
            continue
        tr_rank = int(tr.final_rank.iloc[0])
        r1, r2 = g.iloc[0], g.iloc[1]
        d = r2[col] - r1[col]
        swap = bool(~np.isnan(d) and d > margin)
        delta = 0.0
        if swap:
            if tr_rank == 1:
                breaks += 1; delta = 0.5 - 1.0
            elif tr_rank == 2:
                fixes += 1; delta = 1.0 - 0.5
        per.append(delta)
    per = np.array(per)
    n = len(per)
    bs = np.array([RNG.choice(per, size=n, replace=True).mean() for _ in range(10000)])
    return per.mean(), (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))), fixes, breaks


def base_mrr(R):
    s = n = 0
    for mid, g in R.groupby('mid'):
        tr = g[g.is_truth == 1]
        if tr.empty:
            continue
        r = int(tr.final_rank.iloc[0])
        s += 1.0 / r if r <= 25 else 0.0
        n += 1
    return s / n, n


def fusion_test(R, col):
    """z(-rank) + w*z(prior); w chosen on md5 fit half, MRR on test half (tie-averaged)."""
    z = []
    for mid, g in R.groupby('mid'):
        p = g[col].values.astype(float)
        mu, sd = np.nanmean(p), np.nanstd(p)
        z.append(pd.Series((p - mu) / (sd if sd > 1e-9 else 1.0), index=g.index))
    R = R.copy()
    R['zp'] = pd.concat(z)

    def mrr(sub, w):
        vals = []
        for rep in range(7):
            s = n = 0
            rng = np.random.default_rng(rep)
            for mid, g in sub.groupby('mid'):
                tr = g[g.is_truth == 1]
                if tr.empty:
                    continue
                sc = -g.final_rank.astype(float) + w * g.zp.values + rng.normal(0, 1e-9, len(g))
                order = np.argsort(-sc)
                pos = int(np.where(g.is_truth.values[order] == 1)[0][0]) + 1
                s += 1.0 / pos if pos <= 25 else 0.0
                n += 1
            vals.append(s / n)
        return float(np.mean(vals))

    fit = R[R.mid.map(md5half) == 0]
    test = R[R.mid.map(md5half) == 1]
    grid = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
    sc = {w: mrr(fit, w) for w in grid}
    best = max(sc, key=sc.get)
    return sc, best, mrr(test, 0.0), mrr(test, best)


def main():
    R = load_rows()
    b, n = base_mrr(R)
    print(f'judge rows {len(R)}  mids {n}  base MRR@25 {b:.4f}')

    sets = [('CONTAMINATED', 'envdf.pkl'), ('LEAK-FREE', 'envdf_clean.pkl')]
    for name, fn in sets:
        with open(os.path.join(W, fn), 'rb') as f:
            D = pickle.load(f)
        df = D['df'][3]
        R[name] = build_prior(R, df)
        print(f'\n=== {name}: corpus {D["n_struct"]} structures, {len(df)} bits')
        for m in [0.0, 0.05, 0.10, 0.25]:
            d, ci, w, l = eval_swap(R, name, m)
            print(f'  margin {m:.2f}: dMRR@25 {d:+.4f}  CI [{ci[0]:+.4f},{ci[1]:+.4f}]  fixes {w}  breaks {l}')
        sc, best, bt, bw = fusion_test(R, name)
        print(f'  fusion: w*={best} fit {sc[best]:.4f}; test {bt:.4f} -> {bw:.4f} ({bw-bt:+.4f})')
        print('  fit curve', {k: round(v, 4) for k, v in sc.items()})

    R[['mid', 'CONTAMINATED', 'LEAK-FREE']].to_parquet(os.path.join(W, 'prior_cols.parquet'), index=False)


if __name__ == '__main__':
    main()

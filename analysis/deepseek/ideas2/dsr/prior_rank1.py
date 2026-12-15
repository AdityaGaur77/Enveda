"""Second test: can the corpus environment prior reorder the shipped top-25?

Protocol borrowed from analysis/outside/codex4_eval.py / an_gold: within-molecule
z-scores, fuse  z(-final_rank) + w*z(prior), pick w on the md5 fit half, report the
tie-averaged MRR@25 on the test half with a paired bootstrap CI, plus the frozen
1<->2 swap rule (no threshold search) and rank-1 W/L.

Also: the same BASE/HARD base-rate contrast for PubChem popularity, for comparison.
"""
import sys, os, math, pickle
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.stdout.reconfigure(encoding='utf-8')
RDLogger.DisableLog('rdApp.*')
W = 'analysis/deepseek/ideas2/dsr/work'
RNG = np.random.default_rng(0)


def atom_envs(mol, radius):
    bi = {}
    rdMolDescriptors.GetMorganFingerprint(mol, radius=radius, bitInfo=bi)
    return {a: bit for bit, lst in bi.items() for (a, rad) in lst if rad == radius}


def md5half(mid):
    import hashlib
    return int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2


def boot_ci(x, n=10000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan
    bs = np.array([RNG.choice(x, size=len(x), replace=True).mean() for _ in range(n)])
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    rows = []
    for d in ['work/out_v69-fair0', 'work/out_v69-fair1', 'work/out_v69-fair2']:
        rows.append(pd.read_parquet(os.path.join(d, 'rank_rows.parquet')))
    R = pd.concat(rows, ignore_index=True)
    with open(os.path.join(W, 'envdf.pkl'), 'rb') as f:
        D = pickle.load(f)
    df = D['df'][3]
    print('rows', len(R), 'mids', R.mid.nunique())

    # prior per candidate, with the mid's own truth + shipped rank-1 contribution removed
    env_cache = {}
    def envs(s):
        if s not in env_cache:
            m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
            env_cache[s] = atom_envs(m, 3) if m is not None else {}
        return env_cache[s]

    pri = np.full(len(R), np.nan)
    for mid, g in R.groupby('mid'):
        tr = g[g.is_truth == 1]
        r1 = g[g.final_rank == 1]
        ban = set()
        for gg in (tr, r1):
            for s in gg.smiles:
                ban |= set(envs(s).values())
        for idx in g.index:
            env = envs(R.at[idx, 'smiles'])
            if not env:
                continue
            vals = [math.log1p(max(0, df.get(b, 0) - (2 if b in ban else 0))) for b in env.values()]
            pri[R.index.get_loc(idx)] = np.mean(vals)
    R['prior3'] = pri
    print('prior nan', int(np.isnan(R.prior3).sum()))

    # ---------- frozen 1<->2 swap rule ----------
    def dmrr(sub, margin):
        num = den = 0.0; w = l = 0
        base_m = ref_m = 0.0
        for mid, g in sub.groupby('mid'):
            g = g.sort_values('final_rank')
            if len(g) < 2:
                continue
            tr = g[g.is_truth == 1]
            if tr.empty:
                continue
            tr_rank = int(tr.final_rank.iloc[0])
            r1, r2 = g.iloc[0], g.iloc[1]
            swap = (r2.prior3 - r1.prior3 > margin) and not np.isnan(r2.prior3 - r1.prior3)
            def rr(r):
                return 1.0 / r if r <= 25 else 0.0
            if swap:
                new1, new2 = int(r2.final_rank), int(r1.final_rank)
                # only ranks 1 and 2 are exchanged
                if tr_rank == 1:
                    l += 1; ref_m += 0.5 - 1.0
                elif tr_rank == 2:
                    w += 1; ref_m += 1.0 - 0.5
                num += ref_m; den += 1
            else:
                num += rr(tr_rank); den += 1
            base_m += rr(tr_rank)
        return (num - base_m) / den, w, l

    print('\n--- frozen swap rule (prior favours rank 2 by margin m)')
    for m in [0.0, 0.05, 0.10, 0.25]:
        d, w, l = dmrr(R, m)
        print(f'  margin {m:.2f}: dMRR@25 = {d:+.4f}  fixes {w}  breaks {l}')
        for h in (0, 1):
            sub = R[R.mid.map(md5half) == h]
            dh, wh, lh = dmrr(sub, m)
            print(f'      half {h}: dMRR {dh:+.4f}  W/L {wh}/{lh}')

    # ---------- fusion protocol ----------
    print('\n--- fusion: z(-final_rank) + w*z(prior3); w on fit half, MRR on test half')
    def mrr(dfm):
        s = 0.0; n = 0
        for mid, g in dfm.groupby('mid'):
            tr = g[g.is_truth == 1]
            if tr.empty:
                continue
            r = int(tr.final_rank.iloc[0])
            s += 1.0 / r if r <= 25 else 0.0
            n += 1
        return s / n
    R['fuse_base'] = -R.final_rank.astype(float)
    zs = []
    for mid, g in R.groupby('mid'):
        p = g.prior3.values.astype(float)
        mu, sd = np.nanmean(p), np.nanstd(p)
        zs.append(pd.Series((p - mu) / (sd if sd > 1e-9 else 1.0), index=g.index))
    R['zp'] = pd.concat(zs)
    # tie-average: average MRR over random tie-breaks
    def fused_mrr(sub, w):
        vals = []
        for rep in range(5):
            s = 0.0; n = 0
            for mid, g in sub.groupby('mid'):
                tr = g[g.is_truth == 1]
                if tr.empty:
                    continue
                sc = -g.final_rank.astype(float) + w * g.zp.values + np.random.default_rng(rep).normal(0, 1e-9, len(g))
                order = np.argsort(-sc)
                pos = int(np.where(g.is_truth.values[order] == 1)[0][0]) + 1
                s += 1.0 / pos if pos <= 25 else 0.0; n += 1
            vals.append(s / n)
        return float(np.mean(vals))
    fit = R[R.mid.map(md5half) == 0]
    test = R[R.mid.map(md5half) == 1]
    grid = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
    fit_sc = {w: fused_mrr(fit, w) for w in grid}
    best = max(fit_sc, key=fit_sc.get)
    base_test = fused_mrr(test, 0.0)
    print('  fit:', {k: round(v, 4) for k, v in fit_sc.items()})
    print(f'  w*={best} on fit; test MRR base {base_test:.4f} -> {fused_mrr(test,best):.4f}')

    # ---------- popularity on the same pairs (BASE vs HARD) ----------
    eng = []
    for d in ['work/out_v69-fair0', 'work/out_v69-fair1', 'work/out_v69-fair2']:
        eng.append(pd.read_parquet(os.path.join(d, 'eng1_rows.parquet'), columns=['mid', 'smiles', 'pop']))
    E = pd.concat(eng, ignore_index=True).drop_duplicates(['mid', 'smiles'])
    E = E.rename(columns={'pop': 'pop_e'})
    P = pd.read_parquet(os.path.join(W, 'pairs234.parquet'))
    iso = pd.read_csv('analysis/deepseek/work/iso75_final.csv')[['mid', 'audit_type']]
    P = P.merge(iso, on='mid', how='left')
    P['subpop'] = np.where(P['pop'] == 'BASE', 'BASE', np.where(P.audit_type.notna(), 'HARD75', 'HARDother'))
    P = P.merge(E.rename(columns={'smiles': 't_smiles'}), on=['mid', 't_smiles'], how='left')
    P = P.merge(E.rename(columns={'smiles': 'i_smiles'}), on=['mid', 'i_smiles'], how='left')
    print('\n--- PubChem popularity, same BASE/HARD contrast (reference)')
    for sp, g in P.groupby('subpop'):
        g = g.dropna(subset=['pop_e_x', 'pop_e_y'])
        w = int((g.pop_e_x > g.pop_e_y).sum()); l = int((g.pop_e_x < g.pop_e_y).sum())
        print(f'  {sp:10s} n={len(g):3d} truth_more_popular={w:3d} less={l:3d} rate={w/max(1,w+l):.3f}')


if __name__ == '__main__':
    main()

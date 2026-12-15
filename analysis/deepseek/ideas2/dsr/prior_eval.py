"""Evaluate the corpus environment prior on the real v69-fair pairs.

Primary (pre-registered) falsification: the prior must prefer the truth over the
*shipped* rank-1 more often on the HARD population (truth at 2-25) than it prefers
shipped rank 1 on the BASE population (rank 1 already correct).  If the two rates
match, the prior only reproduces the base rate of "the odd isomer is rarer" and is
worthless as a rank-1 signal.
"""
import sys, os, math, pickle, random
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

sys.stdout.reconfigure(encoding='utf-8')
RDLogger.DisableLog('rdApp.*')
W = 'analysis/deepseek/ideas2/dsr/work'
RNG = np.random.default_rng(0)


def atom_envs(mol, radius):
    bi = {}
    rdMolDescriptors.GetMorganFingerprint(mol, radius=radius, bitInfo=bi)
    env = {}
    for bit, lst in bi.items():
        for (a, rad) in lst:
            if rad == radius:
                env[a] = bit
    return env


def score(mol, df, radius):
    env = atom_envs(mol, radius)
    if not env:
        return np.nan
    vals = [math.log1p(df.get(b, 0)) for b in env.values()]
    return float(np.mean(vals))


def df_adj(df, bits_excl):
    return {b: max(0, c - (1 if b in bits_excl else 0)) for b, c in df.items()} if False else None


def pair_scores(t_smi, i_smi, df, radius):
    mt, mi = Chem.MolFromSmiles(t_smi), Chem.MolFromSmiles(i_smi)
    if mt is None or mi is None:
        return np.nan, np.nan
    et, ei = atom_envs(mt, radius), atom_envs(mi, radius)
    banned = set(et.values()) | set(ei.values())
    # subtract each pair member's own contribution to the document frequency
    def sc(env):
        vals = [math.log1p(max(0, df.get(b, 0) - (1 if b in banned else 0) - (1 if b in banned else 0)))
                for b in env.values()]
        return float(np.mean(vals)) if vals else np.nan
    return sc(et), sc(ei)


def binom_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def boot_ci(x, n=10000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan
    bs = np.array([RNG.choice(x, size=len(x), replace=True).mean() for _ in range(n)])
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    P = pd.read_parquet(os.path.join(W, 'pairs234.parquet'))
    with open(os.path.join(W, 'envdf.pkl'), 'rb') as f:
        D = pickle.load(f)
    df = D['df']
    print('corpus', D['n_struct'], 'bits r2', len(df[2]), 'bits r3', len(df[3]))
    iso = pd.read_csv('analysis/deepseek/work/iso75_final.csv')[['mid', 'audit_type', 'type', 'reason']]
    P = P.merge(iso, on='mid', how='left')
    P['subpop'] = np.where(P['pop'] == 'BASE', 'BASE',
                           np.where(P['audit_type'].notna(), 'HARD75', 'HARDother'))
    print(P.groupby('subpop').size())

    for r in (2, 3):
        out = []
        for _, row in P.iterrows():
            t, i = pair_scores(row.t_smiles, row.i_smiles, df[r], r)
            out.append((t, i))
        P[f't_r{r}'] = [x[0] for x in out]
        P[f'i_r{r}'] = [x[1] for x in out]

    for r in (2, 3):
        print(f'\n=== radius {r}: score = mean log1p(df) over atoms, own+pair contributions removed')
        print(f'{"population":12s} {"n":>4s} {"truth>r1":>9s} {"r1>truth":>9s} {"tie":>4s} {"win rate":>9s} {"binom p":>8s} {"mean delta":>11s} {"95% CI":>22s}')
        for sp, g in P.groupby('subpop'):
            t, i = g[f't_r{r}'].values, g[f'i_r{r}'].values
            ok = ~(np.isnan(t) | np.isnan(i))
            t, i = t[ok], i[ok]
            w = int((t > i + 1e-12).sum()); l = int((t < i - 1e-12).sum()); tie = len(t) - w - l
            lo, hi = boot_ci(t - i)
            print(f'{sp:12s} {len(t):4d} {w:9d} {l:9d} {tie:4d} {w/max(1,w+l):9.3f} {binom_p(w,l):8.3f} {np.mean(t-i):+11.4f} [{lo:+.4f},{hi:+.4f}]')

    print('\n--- HARD75 by audit type (radius 3)')
    g75 = P[P.subpop == 'HARD75']
    for ty, g in g75.groupby('audit_type'):
        t, i = g.t_r3.values, g.i_r3.values
        ok = ~(np.isnan(t) | np.isnan(i)); t, i = t[ok], i[ok]
        w = int((t > i + 1e-12).sum()); l = int((t < i - 1e-12).sum())
        print(f'  {ty}: n={len(t):3d} truth>{w:3d} r1>{l:3d}')

    print('\n--- example pairs (radius 3)')
    for _, row in P[P.subpop == 'HARD75'].head(8).iterrows():
        print(f'  {row.mid} t={row.t_r3:.3f} i={row.i_r3:.3f}  {row.reason[:60]}')
    P.to_parquet(os.path.join(W, 'pairs_scored.parquet'), index=False)


if __name__ == '__main__':
    main()

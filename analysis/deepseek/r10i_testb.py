"""R10 IDEA (b) kill test: do COCONUT / LOTUS / v2-pool carry truths the PubChem tier misses?

Two questions per query:
  (1) which `src` does the truth row carry?           -> who supplies the truth
  (2) marginal coverage: truth_in(pool) - truth_in(pool minus src)  -> what non-PubChem adds
Jitter control: permute `src` across rows within each query (200 draws) and recompute the
best-case marginal coverage; a source that carries no more truth than a random relabel is noise.
"""
import pandas as pd, numpy as np, json
W = 'analysis/deepseek/work/'
rng = np.random.default_rng(5)
NJ = 200

def load(cand_file, q_file, truth_col='truth_skey', qk_c='qk', sk_c='skey'):
    c = pd.read_parquet(W + cand_file)
    q = pd.read_parquet(W + q_file)
    return c, q

out = {}
for name, cf, qf, qk_c, sk_c in [
        ('r5_pubchem', 'r5_pool_cands2_all.parquet', 'r5_queries2_all.parquet', 'qk', 'skey'),
        ('tims', 'r5_pool_cands_tims.parquet', 'r5_queries2_all.parquet', 'qk', 'ck')]:
    c = pd.read_parquet(W + cf)
    q = pd.read_parquet(W + qf)
    if 'truth_skey' not in q.columns:
        q['truth_skey'] = q.key
    # align: tims queries are a subset; keep only qk present
    q = q[q.key.isin(c[qk_c].unique())]
    keymap = dict(zip(q.key, q.truth_skey))
    c = c[c[qk_c].isin(keymap)]
    c['truth'] = c[sk_c].astype(str) == c[qk_c].map(lambda x: str(keymap[x]))
    print(f'\n=== {name}: {c[qk_c].nunique()} queries, {len(c)} rows')
    print('  src shares:', {k: round(float(v), 5) for k, v in
                            (c.src.value_counts(normalize=True)).items()})
    print('  src counts :', c.src.value_counts().to_dict())

    truth_src = c[c.truth].groupby(qk_c).src.agg(lambda s: s.iloc[0])
    print('  truth rows by src:', truth_src.value_counts().to_dict())
    print('  queries with truth present:', c.groupby(qk_c).truth.max().sum(), '/', c[qk_c].nunique())

    # marginal coverage: queries whose truth exists ONLY in a non-pubchem source
    base = c.groupby(qk_c).truth.max()
    percov = c[c.src == 'pubchem'].groupby(qk_c).truth.max().reindex(base.index).fillna(False)
    only_alt = base & ~percov
    print(f'  queries where truth is present overall: {int(base.sum())}/{len(base)}')
    print(f'  ...and NOT in pubchem rows            : {int(only_alt.sum())}  <- the whole prize for (b)')
    # per-source marginal
    for s in c.src.unique():
        sub = c[c.src != s].groupby(qk_c).truth.max().reindex(base.index).fillna(False)
        marg = base & ~sub
        print(f'    remove {s:8s} -> lose truth on {int(marg.sum())} queries')

    # jitter: permute src labels within query, recompute "truth only in non-pubchem"
    hits = []
    for d in range(NJ):
        sh = c.copy()
        sh['src'] = sh.groupby(qk_c).src.transform(lambda x: rng.permutation(x.values))
        b2 = sh.groupby(qk_c).truth.max()
        p2 = sh[sh.src == 'pubchem'].groupby(qk_c).truth.max().reindex(b2.index).fillna(False)
        hits.append(int((b2 & ~p2).sum()))
    hits = np.array(hits)
    print(f'  jitter null (200 draws, permuted src): mean {hits.mean():.2f} '
          f'[q95 {np.quantile(hits,.95):.0f}] vs real {int(only_alt.sum())}')
    out[name] = dict(rows=int(len(c)), queries=int(c[qk_c].nunique()),
                     truth_present=int(base.sum()), only_alt=int(only_alt.sum()),
                     truth_by_src=truth_src.value_counts().to_dict(),
                     jitter_mean=float(hits.mean()), jitter_q95=float(np.quantile(hits, .95)))

# absent-sample census: how many molecules are available to FIT an absent-detector?
print('\n=== absent-sample census')
R = pd.read_parquet(W + 'r5_queries2_all.parquet')
print('  r5_queries2_all: truth_in False =', int((~R.truth_in.astype(bool)).sum()), '/', len(R))
M = pd.read_parquet('work/hardbench/bench_hard_mols.parquet')
print('  bench_hard_mols: n =', len(M), ' truth_win_rank max =', M.truth_win_rank.max(),
      ' -> molecules with truth outside the window:', int((M.truth_win_rank > M.n_window).sum()))
T = None
out['absent_census'] = dict(r5_absent=int((~R.truth_in.astype(bool)).sum()), r5_n=int(len(R)),
                            hb_absent=int((M.truth_win_rank > M.n_window).sum()), hb_n=int(len(M)))
json.dump(out, open(W + 'r10i_testb.json', 'w'), indent=1, default=float)
print('\nsaved r10i_testb.json')

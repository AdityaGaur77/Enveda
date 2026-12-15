"""R10 test C: corrected source marginal (b) + cheap screen for lists whose truth sits
beyond our 25 slots (focus c).

Null controls are label/label permutations, 200 draws:
  (b) permute `src` across all rows  -> how many queries does a non-tier source truth
      supply by chance?
  (c) permute the target label       -> AUC of a refit model under no signal.
"""
import pandas as pd, numpy as np, json
W = 'analysis/deepseek/work/'
rng = np.random.default_rng(13)
NJ = 200
out = {}

# =============================== (b) source marginal
print('=== (b) who supplies the truth')
for name, cf, qf, skc in [('r5', 'r5_pool_cands2_all.parquet', 'r5_queries2_all.parquet', 'skey'),
                          ('tims', 'r5_pool_cands_tims.parquet', 'r8_tims_queries.parquet', 'ck')]:
    c = pd.read_parquet(W + cf)
    q = pd.read_parquet(W + qf)
    tcol = 'truth_skey' if 'truth_skey' in q.columns else 'key'
    truth = dict(zip(q.key.astype(str), q[tcol].astype(str)))
    c = c[c.qk.astype(str).isin(truth)]
    c['truth'] = c[skc].astype(str) == c.qk.astype(str).map(truth)
    nq = c.qk.nunique()
    ts = c[c.truth].groupby('qk').src.agg(lambda s: s.iloc[0])
    base = c.groupby('qk').truth.max()
    perc = (c[(c.src == 'pubchem')].groupby('qk').truth.max()
            .reindex(base.index).fillna(False).astype(bool))
    alt_only = int((base.astype(bool) & ~perc).sum())
    share_alt = float((c.src != 'pubchem').mean())
    nulls = []
    for d in range(NJ):
        s = rng.permutation(c.src.values)
        nulls.append(int((c.assign(truth=c.truth.values,
                                   isnp=(s == 'pubchem')).groupby('qk')
                          .apply(lambda g: g.truth.any() and not g.loc[g.isnp, 'truth'].any(),
                                 include_groups=False)).sum()))
    nulls = np.array(nulls)
    print(f'  {name}: {nq} queries | truth present {int(base.sum())} | truth by src {ts.value_counts().to_dict()}')
    print(f'    truth present and NOT supplied by the PubChem tier: {alt_only}/{nq} = {100*alt_only/nq:.1f}%')
    print(f'    non-tier share of window rows: {100*share_alt:.3f}%  | src-permuted null: mean {nulls.mean():.2f} '
          f'q95 {np.quantile(nulls,.95):.0f}  -> real/null = {alt_only/max(nulls.mean(),1e-9):.0f}x')
    out[name] = dict(queries=int(nq), truth_present=int(base.sum()), alt_only=alt_only,
                     alt_pct=100*alt_only/nq, share_alt_pct=100*share_alt,
                     null_mean=float(nulls.mean()), null_q95=float(np.quantile(nulls,.95)),
                     truth_by_src=ts.value_counts().to_dict())

# =============================== (c) cheap pre-deep screen
print('\n=== (c) can a cheap screen tell which lists hold a truth beyond our slots?')
C = pd.read_parquet('work/hardbench/bench_hard.parquet',
                    columns=['mid', 'pid', 'eng_rank', 'is_truth', 'formula', 'formula_match_DIAG',
                             'formula_lead', 'formula_share', 'mass_ppm', 'tani_leader', 'pop', 'nn'])
M = pd.read_parquet('work/hardbench/bench_hard_mols.parquet',
                    columns=['mid', 'n_window', 'truth_win_rank', 'n_spectra', 'stratum', 'target_mass'])
lead = C[C.eng_rank == 1].merge(M, on='mid')
lead['nform_list'] = C[C.is_truth == 0].groupby('mid').formula.nunique().reindex(lead.mid).values
lead['nform_win'] = lead.n_window
F = pd.DataFrame({
    'log_nwin': np.log1p(lead.n_window),
    'nform_list': lead.nform_list,
    'leader_ppm': lead.mass_ppm.abs(),
    'leader_share': lead.formula_share,
    'tani_leader': lead.tani_leader.fillna(0),
    'log_nspec': np.log1p(lead.n_spectra),
    'leader_nn': lead.nn.fillna(0),
    'leader_pop': np.log1p(lead['pop'].fillna(0)),
})
lead = lead.reset_index(drop=True)
targets = {'beyond25': (lead.truth_win_rank > 25).values.astype(int),
           'not_rank1': (lead.truth_win_rank > 1).values.astype(int)}

def auc(x, y):
    x = np.asarray(x, float); y = np.asarray(y, int)
    p, n = x[y == 1], x[y == 0]
    if len(p) == 0 or len(n) == 0: return np.nan
    return float(np.mean(p[:, None] > n[None, :]) + 0.5 * np.mean(p[:, None] == n[None, :]))

# md5-parity split, frozen before looking at any AUC
h = np.array([int(__import__('hashlib').md5(str(m).encode()).hexdigest(), 16) % 2 for m in lead.mid])
fit, te = h == 0, h == 1
print(f'  split: fit {fit.sum()} / test {te.sum()}   (md5 parity of mid, frozen)')

def fit_logit(Xtr, ytr, Xte):
    Xa = np.column_stack([np.ones(len(Xtr)), Xtr])
    w = np.zeros(Xa.shape[1])
    for _ in range(400):                      # plain Newton-free GD, deterministic
        p = 1 / (1 + np.exp(-Xa @ w))
        w -= 0.5 * Xa.T @ (p - ytr) / len(ytr)
    Xb = np.column_stack([np.ones(len(Xte)), Xte])
    return 1 / (1 + np.exp(-Xb @ w))

for tn, y in targets.items():
    print(f'\n  target {tn}: base rate {100*y.mean():.1f}% (n={y.sum()})')
    for fn in F.columns:
        a = auc(F[fn][te], y[te])
        print(f'    {fn:12s} test AUC {a:.3f}')
    feats = ['log_nwin', 'nform_list', 'tani_leader', 'leader_nn']
    mu = F[feats][fit].mean(); sd = F[feats][fit].std().replace(0, 1)
    Xtr = ((F[feats][fit] - mu) / sd).values; Xte = ((F[feats][te] - mu) / sd).values
    p = fit_logit(Xtr, y[fit].astype(float), Xte)
    a = auc(p, y[te])
    nulls = []
    for d in range(NJ):
        ysh = rng.permutation(y)
        ps = fit_logit(Xtr, ysh[fit].astype(float), Xte)
        nulls.append(auc(ps, ysh[te]))
    nulls = np.array(nulls)
    print(f'    -> 4-feature logistic, fit on fit-half: TEST AUC {a:.3f} | '
          f'label-shuffle null (200 draws) {nulls.mean():.3f} +- {nulls.std():.3f}, '
          f'q95 {np.quantile(nulls,.95):.3f}, z={(a-nulls.mean())/nulls.std():.1f}')
    out[tn] = dict(base=float(y.mean()), n=int(y.sum()), model_auc=float(a),
                   null_mean=float(nulls.mean()), null_sd=float(nulls.std()),
                   single={fn: auc(F[fn][te], y[te]) for fn in F.columns})

json.dump(out, open(W + 'r10i_testc.json', 'w'), indent=1, default=float)
print('\nsaved r10i_testc.json')

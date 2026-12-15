"""R10 test C2 (focus c): a frozen cheap screen for 'the truth is beyond our 25 slots'.

One feature survives the md5 split without fitting: log(1+n_window), the size of the
+/-10 ppm window the list was drawn from. Reported as a threshold-free AUC on the test
half plus a gate table, with a 200-draw label-permutation null on the same half.
No model is fitted, so nothing can be crowned post hoc; the 4-feature logistic in
r10i_testc.py diverged and is dropped rather than tuned.
"""
import pandas as pd, numpy as np, json, hashlib
W = 'analysis/deepseek/work/'
rng = np.random.default_rng(21)
NJ = 200
C = pd.read_parquet('work/hardbench/bench_hard.parquet',
                    columns=['mid', 'eng_rank', 'is_truth', 'formula', 'formula_share',
                             'mass_ppm', 'tani_leader', 'pop', 'nn'])
M = pd.read_parquet('work/hardbench/bench_hard_mols.parquet',
                    columns=['mid', 'n_window', 'truth_win_rank', 'n_spectra', 'stratum'])
lead = C[C.eng_rank == 1].merge(M, on='mid').reset_index(drop=True)
lead['nform_list'] = C[C.is_truth == 0].groupby('mid').formula.nunique().reindex(lead.mid).values
y = (lead.truth_win_rank > 25).values.astype(int)
h = np.array([int(hashlib.md5(str(m).encode()).hexdigest(), 16) % 2 for m in lead.mid])
fit, te = h == 0, h == 1
print(f'split: fit {fit.sum()} / test {te.sum()}  | target beyond25 base rate {100*y.mean():.1f}%')

def auc(x, y):
    x = np.asarray(x, float); y = np.asarray(y, int)
    p, n = x[y == 1], x[y == 0]
    return float(np.mean(p[:, None] > n[None, :]) + 0.5 * np.mean(p[:, None] == n[None, :]))

feats = {'log_nwin': np.log1p(lead.n_window), 'leader_share': lead.formula_share,
         'leader_ppm': lead.mass_ppm.abs(), 'nform_list': lead.nform_list,
         'tani_leader': lead.tani_leader.fillna(0), 'log_nspec': np.log1p(lead.n_spectra)}
out = {}
print('\nfeature            test AUC   null mean +- sd (200 label shuffles)   z')
for k, v in feats.items():
    a = auc(v[te], y[te])
    null = np.array([auc(v[te], rng.permutation(y[te])) for _ in range(NJ)])
    z = (a - null.mean()) / (null.std() + 1e-12)
    print(f'  {k:14s} {a:.3f}      {null.mean():.3f} +- {null.std():.3f}            {z:6.1f}')
    out[k] = dict(test_auc=a, null_mean=float(null.mean()), null_sd=float(null.std()), z=float(z))

# gate table for the surviving feature, thresholds fixed on the FIT half
print('\ngate: log(1+n_window) > t   (thresholds fixed on the fit half)')
v = feats['log_nwin']
rows = []
for tq in (0.50, 0.70, 0.80, 0.90):
    t = float(np.quantile(v[fit], tq))
    fire = v[te] > t
    if fire.sum() == 0: continue
    prec = y[te][fire].mean(); rec = y[te][fire].sum() / y[te].sum()
    # jitter: same gate on 200 label shuffles -> precision if nothing were there
    pn = np.array([rng.permutation(y[te])[fire].mean() for _ in range(NJ)])
    print(f'  t={t:5.2f} (fit q{int(tq*100)}): fire {100*fire.mean():5.1f}% of lists | '
          f'precision {100*prec:5.1f}% | recall {100*rec:5.1f}% | '
          f'jitter precision {100*pn.mean():5.1f}% +- {100*pn.std():.1f} z={(prec-pn.mean())/(pn.std()+1e-12):.1f}')
    rows.append(dict(t=t, fire=float(fire.mean()), prec=float(prec), rec=float(rec),
                     jit=float(pn.mean())))
out['gates'] = rows
# what a *perfect* screen would be worth: the lists that make up the beyond-25 bucket
print(f'\nbeyond-25 bucket = {y.sum()} lists ({100*y.mean():.1f}% of the bench).')
print(f'  of those, truth present in window at all: 100% (bench builds only in-window molecules)')
json.dump(out, open(W + 'r10i_testc2.json', 'w'), indent=1, default=float)
print('saved r10i_testc2.json')

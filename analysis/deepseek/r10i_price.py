"""R10 final arithmetic: top-k formula coverage curve, the ppm formula-confidence gate
table with a label-shuffle null, and the ceiling price of a second-formula deep search.
"""
import pandas as pd, numpy as np, json
W = 'analysis/deepseek/work/'
rng = np.random.default_rng(31)
NJ = 200

# ---- (a) how many formulas must be tried to cover the leader-wrong truth formulas?
Ok = pd.read_parquet(W + 'r10i_testa_win.parquet')
cov = {k: float((Ok.pos_cnt <= k).mean()) for k in (1, 2, 3, 5, 10)}
pool_cost = {k: 0 for k in ()}
print('=== (a) truth-formula coverage by number of count-ranked window formulas tried')
for k, v in cov.items():
    print(f'  top-{k:<2d}: {100*v:5.1f}%')

# cost: candidates in formula1..k
n = np.arange(len(Ok))
sel = [int(Ok.iloc[i].nform) for i in range(len(Ok))]

# ---- (c) the ppm formula-confidence gate (leader wrong vs right), bench_hard
C = pd.read_parquet('work/hardbench/bench_hard.parquet',
                    columns=['mid', 'eng_rank', 'formula_match_DIAG', 'mass_ppm', 'formula_share'])
lead = C[C.eng_rank == 1].reset_index(drop=True)
y = (lead.formula_match_DIAG == 0).values.astype(int)
ppm = lead.mass_ppm.abs().values
print(f'\n=== ppm screen: P(leader formula wrong) = {100*y.mean():.2f}% (n={y.sum()}/{len(y)})')
def auc(x, y):
    p, n_ = x[y == 1], x[y == 0]
    return float(np.mean(p[:, None] > n_[None, :]) + 0.5 * np.mean(p[:, None] == n_[None, :]))
a = auc(ppm, y)
null = np.array([auc(ppm, rng.permutation(y)) for _ in range(NJ)])
print(f'  AUC(|leader ppm| -> formula wrong) = {a:.3f}  null {null.mean():.3f} +- {null.std():.3f} '
      f'-> z = {(a-null.mean())/null.std():.1f}')
print('  gate: declare formula doubtful if |ppm| > t')
for t in (1.0, 2.0, 3.0, 4.0, 5.0):
    f = ppm > t
    if f.sum() == 0: continue
    prec = y[f].mean(); rec = y[f].sum() / y.sum()
    pn = np.array([rng.permutation(y)[f].mean() for _ in range(NJ)])
    print(f'    t={t:.1f} ppm: fires {100*f.mean():5.1f}% of lists | precision {100*prec:5.1f}% | '
          f'recall {100*rec:5.1f}% | shuffle-null precision {100*pn.mean():4.1f}% z={(prec-pn.mean())/(pn.std()+1e-12):5.1f}')

# ---- ceiling price of idea (a) on top of the submitted p531dp deep stage (+0.043 honest)
DEEP = 0.043
Pw = float(y.mean())                     # leader formula wrong
cov3 = cov[3]                            # window top-3 formula coverage
rescue = 0.871                           # R5 fused top-25 truth-in-pool recall
ceiling = DEEP * Pw * cov3 / 1.0         # deep value currently realised on wrong-formula lists = 0
print(f'\n=== price of (a), on top of the submitted deep stage (R10_FULL honest +{DEEP})')
print(f'  deep value stranded on wrong-formula lists = {DEEP} x {Pw:.4f} = {DEEP*Pw:.4f}')
print(f'  window top-3 formula coverage             = {cov3:.3f}')
print(f'  -> ceiling on (a)                          = {ceiling:.4f} MRR  (before rescue losses)')
print(f'  cost: same-formula pool median {Ok.pool1.median():.0f} rows -> formula1+2 {Ok.pool2.median():.0f} rows'
      f' = {Ok.pool2.median()/max(Ok.pool1.median(),1):.2f}x CP/V11 work, and it lands on {100*Pw:.1f}% of lists')
json.dump(dict(cov=cov, ppm_auc=a, ppm_null=float(null.mean()), p_wrong=Pw, ceiling=ceiling,
               pool1=float(Ok.pool1.median()), pool2=float(Ok.pool2.median())),
          open(W + 'r10i_price.json', 'w'), indent=1, default=float)
print('saved r10i_price.json')

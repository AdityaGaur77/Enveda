"""R10 IDEA (a) kill test: can a CHEAP window score pick the truth formula better than
"most populous formula", and what does a 2-formula deep pool cost?

Protocol: drop the truth row, group the remaining +/-10ppm pool by molecular formula,
rank formulas by score, ask where the truth formula lands. 200-draw jitter control:
permute score->formula assignment within each query (same formula set, same score
multiset, no information).
"""
import pandas as pd, numpy as np, json, time
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog('rdApp.*')
W = 'analysis/deepseek/work/'
rng = np.random.default_rng(7)
NJ = 200

q = pd.read_parquet(W + 'r5_queries2_all.parquet')
c = pd.read_parquet(W + 'r5_pool_cands2_all.parquet')
print('queries', len(q), 'cands', len(c))

# --- formula + exact mass per unique smiles
sm = pd.unique(c.smiles.astype(str))
t0 = time.time()
fmap, mmap_ = {}, {}
for s in sm:
    m = Chem.MolFromSmiles(s)
    if m is None:
        fmap[s] = None; mmap_[s] = np.nan; continue
    fmap[s] = Chem.rdMolDescriptors.CalcMolFormula(m)
    mmap_[s] = Descriptors.ExactMolWt(m)
print('formula for', len(sm), 'unique smiles in %.1fs' % (time.time() - t0))
c['formula'] = c.smiles.astype(str).map(fmap)
c['cmass'] = c.smiles.astype(str).map(mmap_)
print('unparsed rows', int(c.formula.isna().sum()))

# --- drop the truth row (we must not see it)
c['is_truth'] = c.skey.astype(str) == c.qk.astype(str)
# truth_skey from queries is authoritative
c = c.merge(q[['key', 'truth_skey', 'formula', 'exact_mass', 'truth_in']]
            .rename(columns={'key': 'qk', 'formula': 'q_formula'}), on='qk', how='left')
c['is_truth'] = c.skey.astype(str) == c.truth_skey.astype(str)
print('truth rows found in pool', c.groupby('qk').is_truth.max().sum(), '/', len(q))
c = c[~c.is_truth].copy()

c['ppm'] = (c.cmass - c.exact_mass) / c.exact_mass * 1e6

# --- group to formula ballot
rows = []
for qk, g in c.groupby('qk', sort=False):
    qf = g.q_formula.iloc[0]
    gg = g.dropna(subset=['formula'])
    agg = gg.groupby('formula').agg(n=('skey', 'size'), spop=('pop', 'sum'),
                                    amass=('cmass', 'mean')).reset_index()
    agg['appm'] = ((agg.amass - g.exact_mass.iloc[0]) / g.exact_mass.iloc[0] * 1e6).abs()
    # per-formula mean |ppm| of its members (a mass-consistency score)
    agg['mppm'] = gg.groupby('formula').ppm.apply(lambda x: x.abs().mean()).values
    rows.append((qk, qf, agg))
print('ballots built', len(rows))

SCORES = {
    'count': lambda a: -a.n.values,
    'sumpop': lambda a: -a.spop.values,
    'mass_ppm': lambda a: a.appm.values,
    'member_ppm': lambda a: a.mppm.values,
    # cheap combos (no tuning beyond a fixed rank-average)
    'cnt+ppm': lambda a: np.argsort(np.argsort(-a.n.values)) + np.argsort(np.argsort(a.appm.values)),
}

def evaluate(score_fn, jitter=0, seed=0):
    r1 = r2 = r3 = 0; n = 0; sizes1 = []; sizes2 = []; nform = []
    rr = np.random.default_rng(seed)
    for qk, qf, a in rows:
        if qf not in set(a.formula):
            continue
        v = score_fn(a).astype(float)
        if jitter:
            v = rr.permutation(v)
        order = a.formula.values[np.argsort(v, kind='stable')]
        pos = int(np.where(order == qf)[0][0]) + 1
        r1 += pos == 1; r2 += pos <= 2; r3 += pos <= 3; n += 1
        sizes1.append(int(a.n.values[np.argsort(v)[0]]))
        sizes2.append(int(a.n.values[np.argsort(v)[:2]].sum()))
        nform.append(len(a))
    return dict(n=n, r1=r1 / n, r2=r2 / n, r3=r3 / n,
                med_pool1=float(np.median(sizes1)), med_pool2=float(np.median(sizes2)),
                p90_pool2=float(np.quantile(sizes2, .9)), med_nform=float(np.median(nform))), nform

out = {}
print('\n%-11s %5s %7s %7s %7s %9s %9s %9s' % ('score', 'n', 'r1%', 'r<=2%', 'r<=3%', 'pool_f1', 'pool_f2', 'p90_f2'))
for k, fn in SCORES.items():
    m, nf = evaluate(fn)
    out[k] = m
    print('%-11s %5d %6.1f%% %6.1f%% %6.1f%% %9.1f %9.1f %9.1f'
          % (k, m['n'], 100*m['r1'], 100*m['r2'], 100*m['r3'], m['med_pool1'], m['med_pool2'], m['p90_pool2']))

# --- jitter control: 200 permutations of score->formula per query (same multiset)
print('\njitter control (200 draws, permuted score->formula within query)')
for k, fn in SCORES.items():
    draws = [evaluate(fn, jitter=1, seed=s)[0] for s in range(NJ)]
    a1 = np.array([d['r1'] for d in draws]); a2 = np.array([d['r2'] for d in draws])
    a3 = np.array([d['r3'] for d in draws])
    real = out[k]
    print('  %-11s r1 %5.2f%% [%5.2f,%5.2f]  r2 %5.2f%%   real %5.2f%%  gain_r1 %+6.2fpp  z=%5.1f'
          % (k, 100*a1.mean(), 100*np.quantile(a1, .025), 100*np.quantile(a1, .975),
             100*a2.mean(), 100*real['r1'], 100*(real['r1'] - a1.mean()),
             (real['r1'] - a1.mean()) / (a1.std() + 1e-9)))
    out[k]['jitter_r1'] = float(a1.mean()); out[k]['jitter_r1_sd'] = float(a1.std())
    out[k]['jitter_r2'] = float(a2.mean()); out[k]['jitter_r3'] = float(a3.mean())

# --- coverage: is truth formula even present?
tot = len(rows); pres = sum(1 for _, qf, a in rows if qf in set(a.formula))
print(f'\ntruth formula present in the (truth-removed) window: {pres}/{tot} = {100*pres/tot:.1f}%')
json.dump({'scores': out, 'truth_formula_present': pres, 'n': tot},
          open(W + 'r10i_testa.json', 'w'), indent=1, default=float)
print('saved r10i_testa.json')

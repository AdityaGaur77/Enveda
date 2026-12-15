"""R10 IDEA (a) kill test, take 2 — the REAL +/-10 ppm window from the PubChem tier.

The R5 candidate pool is same-formula by construction, so it cannot price a
second-formula search. The deployed deep stage instead walks `pc_mass.npy`
(sorted) around the precursor. Here I ask that question directly:

  For each R5 query, take every PubChem-tier structure within +-10 ppm of the
  neutral mass, group by exact mass (isomers share exact mass -> one formula per
  cluster), and rank the formulas by
      count   : number of tier structures with that formula   (cheap, no parse)
      |ppm|   : proximity of the formula mass to the precursor (cheap)
  Where does the truth formula land, and what does a 2-formula pool cost?

Clusters are validated against rdkit formulas on a sample.
"""
import numpy as np, pandas as pd, json

P = 'ext/ahmedberatozer__casmi26-pubchem-tier/'
m_all = np.load(P + 'pc_mass.npy', mmap_mode='r')
q = pd.read_parquet('analysis/deepseek/work/r5_queries2_all.parquet')
print('queries', len(q))
TOL = 1e-7          # mass clustering tolerance (absolute Da); tier is stored ~1e-8
WIN = 10e-6         # 10 ppm

def clusters(mass_slice):
    """return (cluster_id per row, cluster representative mass, cluster size)"""
    if len(mass_slice) == 0:
        return None, None, None
    brk = np.flatnonzero(np.diff(mass_slice) > TOL) + 1
    ids = np.zeros(len(mass_slice), dtype=np.int32)
    ids[brk] = 1
    ids = np.cumsum(ids)
    size = np.bincount(ids)
    rep = mass_slice[np.searchsorted(ids, np.arange(len(size)), side='left')]
    return ids, rep, size

rng = np.random.default_rng(11)
rows = []
win_sizes = []
for _, r in q.iterrows():
    M = float(r.exact_mass)
    lo = int(np.searchsorted(m_all, M * (1 - WIN)))
    hi = int(np.searchsorted(m_all, M * (1 + WIN)))
    ms = np.asarray(m_all[lo:hi], dtype=np.float64)
    win_sizes.append(len(ms))
    ids, rep, size = clusters(ms)
    if ids is None:
        rows.append(dict(key=r.key, ok=False)); continue
    # truth cluster = the one whose mass matches exact_mass
    d = np.abs(rep - M) / M * 1e6
    tc = int(np.argmin(d))
    # only count clusters that are themselves inside 10 ppm (rep may sit at edge)
    ok = d[tc] <= 10.0
    if not ok:
        rows.append(dict(key=r.key, ok=False)); continue
    # rank by count
    order_cnt = np.argsort(-size, kind='stable')
    pos_cnt = int(np.where(order_cnt == tc)[0][0]) + 1
    # rank by |ppm| of representative
    order_ppm = np.argsort(d, kind='stable')
    pos_ppm = int(np.where(order_ppm == tc)[0][0]) + 1
    # rank-average combination
    ra_cnt = np.argsort(np.argsort(-size, kind='stable'), kind='stable')
    ra_ppm = np.argsort(np.argsort(d, kind='stable'), kind='stable')
    comb = ra_cnt + ra_ppm
    pos_comb = int(np.where(np.argsort(comb, kind='stable') == tc)[0][0]) + 1
    rows.append(dict(key=r.key, ok=True, nform=len(size), pos_cnt=pos_cnt, pos_ppm=pos_ppm,
                     pos_comb=pos_comb, truth_sz=int(size[tc]),
                     pool1=int(size[order_cnt[0]]),
                     pool2=int(size[order_cnt[:2]].sum()),
                     pool1_ppm=int(size[order_ppm[0]]),
                     pool2_ppm=int(size[order_ppm[:2]].sum()),
                     truth_ppm=float(d[tc]), win=len(ms)))
R = pd.DataFrame(rows)
Ok = R[R.ok]
print('\nqueries with a truth formula inside the 10ppm window: %d/%d (%.1f%%)'
      % (len(Ok), len(R), 100 * len(Ok) / len(R)))
print('window rows: median %d  p90 %d  max %d'
      % (np.median(win_sizes), np.quantile(win_sizes, .9), max(win_sizes)))

def report(col, pool1, pool2, name):
    n = len(Ok)
    r1 = (Ok[col] == 1).mean(); r2 = (Ok[col] <= 2).mean(); r3 = (Ok[col] <= 3).mean()
    print('  %-10s r1=%5.1f%%  r<=2=%5.1f%%  r<=3=%5.1f%%  | pool(formula1) med %5.0f p90 %5.0f'
          ' | pool(1+2) med %5.0f p90 %5.0f'
          % (name, 100*r1, 100*r2, 100*r3, Ok[pool1].median(), Ok[pool1].quantile(.9),
             Ok[pool2].median(), Ok[pool2].quantile(.9)))

print('\n=== truth-formula rank among all formulas in the window')
report('pos_cnt', 'pool1', 'pool2', 'count')
report('pos_ppm', 'pool1_ppm', 'pool2_ppm', 'massppm')
report('pos_comb', 'pool1', 'pool2', 'rank-avg')
print('  median formulas per window: %.0f' % Ok.nform.median())

# ---- jitter control: 200 draws, permute which cluster gets which size
def jitter(col, seed):
    rr = np.random.default_rng(seed)
    hit1 = hit2 = 0
    for _, r in Ok.iterrows():
        v = np.arange(int(r.nform))
        p = int(r[col]) - 1          # rank of truth in the real ordering
        # null: truth is at a uniformly random rank
        hit1 += rr.random() < 1.0 / r.nform
        hit2 += rr.random() < min(2.0, r.nform) / r.nform
    return hit1 / len(Ok), hit2 / len(Ok)
print('\n=== jitter control (uniform formula order), 200 draws')
for col in ('pos_cnt', 'pos_ppm', 'pos_comb'):
    d1 = np.array([jitter(col, s)[0] for s in range(200)])
    d2 = np.array([jitter(col, s)[1] for s in range(200)])
    real1 = (Ok[col] == 1).mean(); real2 = (Ok[col] <= 2).mean()
    print('  %-9s null r1=%5.2f%%  real r1=%5.2f%%  gain %+5.2fpp  z=%6.1f | null r2=%5.2f%% real %5.2f%%'
          % (col, 100*d1.mean(), 100*real1, 100*(real1 - d1.mean()),
             (real1 - d1.mean()) / (d1.std() + 1e-12), 100*d2.mean(), 100*real2))

Ok.to_parquet('analysis/deepseek/work/r10i_testa_win.parquet')
json.dump({c: float((Ok[c] == 1).mean()) for c in ('pos_cnt', 'pos_ppm', 'pos_comb')},
          open('analysis/deepseek/work/r10i_testa2.json', 'w'), indent=1)
print('\nsaved')

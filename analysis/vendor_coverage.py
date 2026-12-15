"""Per-depositor coverage: share of panel truths (enveda-np-examples) vs share of all pool candidates per source.

Reads "source<TAB>cid" lines from stdin (awk-filtered SID-Map) and keeps only pool CIDs.
Writes work/vendor_coverage.csv and prints the sources with the highest truth coverage and likelihood ratio.
"""
import sys

import numpy as np
import pandas as pd

P = r'C:/Users/adity/Downloads/Enveda/ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/'
pool_cid = np.load(P + 'pool_cid.npy').astype(np.int64)
panel = pd.read_parquet(r'C:/Users/adity/Downloads/Enveda/work/panel/panel_A.parquet')
truth_cids = set(pool_cid[panel.truth_pid.dropna().astype(int).values].tolist()) - {0}
pool_mask = np.zeros(200_000_000, bool)
pool_mask[pool_cid[(pool_cid > 0) & (pool_cid < 200_000_000)]] = True
pairs = set()
for ch in pd.read_csv(sys.stdin, sep='\t', header=None, names=['src', 'cid'], dtype={'src': 'category', 'cid': 'float64'},
                      chunksize=10_000_000, quoting=3, on_bad_lines='skip'):
    ch = ch[ch.cid.notna()]
    c = ch.cid.values.astype(np.int64)
    keep = (c < 200_000_000) & pool_mask[np.minimum(c, 199_999_999)]
    sub = ch[keep]
    pairs.update(zip(sub.src.astype(str).values, sub.cid.values.astype(np.int64)))
df = pd.DataFrame(list(pairs), columns=['src', 'cid'])
n_pool = int(((pool_cid > 0)).sum()); n_truth = len(truth_cids)
g = df.groupby('src').cid.agg(n_pool_cids='nunique', n_truth=lambda s: len(truth_cids.intersection(s.values)))
g['truth_share'] = g.n_truth / n_truth
g['pool_share'] = g.n_pool_cids / n_pool
g['lr'] = (g.truth_share + 1e-3) / (g.pool_share + 1e-3)
g = g.sort_values('truth_share', ascending=False)
g.to_csv(r'C:/Users/adity/Downloads/Enveda/work/vendor_coverage.csv')
pd.set_option('display.width', 200)
print('panel truth CIDs', n_truth, '| pool CIDs', n_pool)
print(g.head(40).round(4).to_string())

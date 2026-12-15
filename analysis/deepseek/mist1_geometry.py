"""Compare the within-list log-likelihood geometry: timsTOF harness lists vs the real test lists.

The promotion rule fires when the best challenger's ll exceeds the leader's by a margin. Whether a given nats margin
is a rare or a common event depends on the within-list sd of ll, which is a property of the candidate list, not of
the model. This prints both distributions side by side.
"""
import json
import os

import numpy as np

ROOT = r'C:\Users\adity\Downloads\Enveda'
d = np.load(os.path.join(ROOT, 'work', 'frigid', 'mist_rerank_fair_rows.npz'), allow_pickle=True)
strata = np.asarray(d['strata'])

rows = []
for i in range(len(strata)):
    ll = np.asarray(d[f'll_{i}'], float)
    t = np.asarray(d[f't_{i}'], bool)
    ok = ll > -1e8
    if not ok.any():
        continue
    v = ll[ok]
    rows.append(dict(s=str(strata[i]), n=int(ok.sum()), sd=float(v.std()),
                     gap_nats=float(v.max() - ll[0]) if ok[0] else np.nan,
                     gap_sd=float((v.max() - ll[0]) / (v.std() + 1e-9)) if ok[0] else np.nan))

out = {}
for s in ('tims', 'np'):
    sub = [r for r in rows if r['s'] == s]
    g = np.array([r['gap_nats'] for r in sub], float)
    gs = np.array([r['gap_sd'] for r in sub], float)
    sd = np.array([r['sd'] for r in sub], float)
    out[s] = dict(
        n=len(sub), median_list_sd=round(float(np.median(sd)), 1), q10_sd=round(float(np.percentile(sd, 10)), 1),
        q90_sd=round(float(np.percentile(sd, 90)), 1),
        scored_per_list=round(float(np.mean([r['n'] for r in sub])), 1),
        median_gap_nats=round(float(np.median(g)), 2),
        share_gap_gt_0=round(float((g > 0).mean()), 3),
        share_gap_gt_5nats=round(float((g > 5).mean()), 3),
        share_gap_gt_10nats=round(float((g > 10).mean()), 3),
        share_gap_gt_20nats=round(float((g > 20).mean()), 3),
        share_gap_gt_1sd=round(float((gs > 1).mean()), 3),
        median_gap_sd=round(float(np.median(gs)), 2),
        q90_gap_sd=round(float(np.percentile(gs, 90)), 2))

real = json.load(open(os.path.join(ROOT, 'analysis', 'deepseek', 'mist1_realgap.json')))
rg = np.array([r['gap_nats'] for r in real['lists']], float)
rs = np.array([r['gap_sd'] for r in real['lists']], float)
out['real_test_visible12'] = dict(
    n=len(rg), leader_is_max=real['leader_is_max'],
    median_gap_nats=round(float(np.median(rg)), 2), share_gap_gt_0=round(float((rg > 0).mean()), 3),
    share_gap_gt_5nats=round(float((rg > 5).mean()), 3), share_gap_gt_10nats=round(float((rg > 10).mean()), 3),
    share_gap_gt_20nats=round(float((rg > 20).mean()), 3), share_gap_gt_1sd=round(float((rs > 1).mean()), 3),
    median_gap_sd=round(float(np.median(rs)), 2), q90_gap_sd=round(float(np.percentile(rs, 90)), 2),
    note='these 12 visible lists are library-hit leaders the hidden run skips (LIB_MAX >= 0.9)')

json.dump(out, open(os.path.join(ROOT, 'analysis', 'deepseek', 'mist1_geometry.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))

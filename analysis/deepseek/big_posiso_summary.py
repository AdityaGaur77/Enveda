import os, json
import numpy as np, pandas as pd
OUT = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
S3 = pd.read_json(os.path.join(OUT, 'posiso_stage3.json'))
S4 = pd.read_json(os.path.join(OUT, 'posiso_stage4.json'))
I3 = pd.read_json(os.path.join(OUT, 'posiso_iso_reach.json'))
I4 = pd.read_json(os.path.join(OUT, 'posiso_iso_stage4.json'))
print('=== hardbench stage3')
print('n', len(S3))
print('reach1/2/3 %', [round(100 * S3[c].mean(), 2) for c in ('reach1', 'reach2', 'reach3')])
for c in ('decoys1', 'decoys3'):
    print(c, 'p25/50/75/90', np.percentile(S3[c], [25, 50, 75, 90]).round(0))
for st in ('np', 'tims'):
    s = S3[S3.stratum == st]
    print(st, 'n', len(s), 'reach3', round(100 * s.reach3.mean(), 2),
          'decoys3 med', s.decoys3.median())
oc = S3[~S3.in_cap]
print('out_cap n', len(oc), 'reach3', round(100 * oc.reach3.mean(), 2))
print()
print('=== hardbench stage4 (reached n=%d)' % S4.mid.nunique())
for cfg in ('lite', 'base'):
    s = S4[S4.cfg == cfg]
    print(cfg, 'n', len(s),
          'sib top1', round(100 * (s.rank_sib == 1).mean(), 2),
          'sib top3', round(100 * (s.rank_sib <= 3).mean(), 2),
          'aug top1', round(100 * (s.rank_aug == 1).mean(), 2),
          'aug top3', round(100 * (s.rank_aug <= 3).mean(), 2),
          'aug median', s.rank_aug.median())
print()
print('=== isobench')
print('n', len(I3), 'reach1', round(100 * I3.reach1.mean(), 2), 'reach3', round(100 * I3.reach3.mean(), 2),
      'decoys med', I3.decoys.median(), 'p90', np.percentile(I3.decoys, 90))
R = I4[I4.reach3]
print('reached n', len(R), 'sib top1', round(100 * (R.rank_sib == 1).mean(), 2),
      'sib top3', round(100 * (R.rank_sib <= 3).mean(), 2),
      'aug top1', round(100 * (R.rank_aug == 1).mean(), 2),
      'aug top3', round(100 * (R.rank_aug <= 3).mean(), 2), 'aug median', R.rank_aug.median())
print()
print('=== gain arithmetic (MRR@25, 125 public molecules, class-3 share 0.42)')
for tag, reach, p1 in [('hardbench reach3 x aug top1', 0.0807, 0.0258),
                       ('hardbench reach3 x sib top1', 0.0807, 0.0901),
                       ('isobench  reach3 x aug top1', 0.0488, 0.0417),
                       ('isobench  reach3 x sib top1', 0.0488, 0.2083)]:
    prom = 0.42 * reach * p1
    print(f'{tag:34s} promoted/all={100*prom:.3f}%  molecules={prom*125:.2f}  gain if rank1={prom*125/125:.4f}')
for tag, reach in [('hardbench oracle reach3', 0.0807), ('isobench  oracle reach3', 0.0488),
                   ('hardbench pos_top3 (any-move ceiling)', 0.211)]:
    prom = 0.42 * reach
    print(f'{tag:34s} promoted/all={100*prom:.2f}%  molecules={prom*125:.1f}  gain at rank1={prom:.4f}')

import os, json
import numpy as np, pandas as pd
OUT = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
N = pd.read_json(os.path.join(OUT, 'posiso_stage4_neural.json'))
S3 = pd.read_json(os.path.join(OUT, 'posiso_stage3.json'))
N = N.merge(S3[['mid', 'in_cap']], on='mid', how='left')
print('neural n', len(N), 'incap', int(N.in_cap.sum()))
for tag, s in [('all', N), ('np', N[N.stratum == 'np']), ('tims', N[N.stratum == 'tims'])]:
    print(tag, 'n', len(s), 'sib top1', round(100 * (s.rank_sib == 1).mean(), 2),
          'sib top3', round(100 * (s.rank_sib <= 3).mean(), 2),
          'aug top1', round(100 * (s.rank_aug == 1).mean(), 2),
          'aug top3', round(100 * (s.rank_aug <= 3).mean(), 2), 'med aug', s.rank_aug.median())
print()
for tag, reach, p1, p2 in [('hardbench lite aug top1', 0.0807, 0.0258, 0.185),
                           ('hardbench neural aug top1', 0.0807, 0.176, 0.386),
                           ('hardbench neural, tims params', 0.078, 0.196, 0.500),
                           ('isobench lite aug top1', 0.0488, 0.0417, 0.250)]:
    q1 = 0.42 * reach * p1
    q13 = 0.42 * reach * p2
    print(f'{tag:32s} rank1: prom/all={100*q1:.3f}% mol={q1*125:.2f} gain={q1:.4f} | '
          f'top3: prom/all={100*q13:.3f}% mol={q13*125:.2f} gain@~rank2-3={q13*0.003*125:.4f}')

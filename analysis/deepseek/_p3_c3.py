import os, json
import pandas as pd, numpy as np
R = r'C:\Users\adity\Downloads\Enveda'
B = pd.read_parquet(os.path.join(R,'work/hardbench/bench_hard.parquet'))
M = pd.read_parquet(os.path.join(R,'work/hardbench/bench_hard_mols.parquet'))
print('bench rows', len(B), 'mols', B.mid.nunique(), 'mols file', len(M))
print('stratum', B.groupby('stratum').mid.nunique().to_dict())
g = B.groupby('mid').agg(n=('pid','size'), ntruth=('is_truth','sum'), key=('key','first'))
M2 = M.set_index('mid')
g['stratum'] = M2['stratum']
g['key_truth'] = M2['key']
g['key_sanpier'] = M2['sanpier_key']
print('ntruth distribution', g.ntruth.value_counts().to_dict())
c3 = g[g.ntruth==0]
print('class3 mols', len(c3), 'by stratum', c3.groupby('stratum').size().to_dict())
print('class3 share', len(c3)/len(g))
print('key==sanpier_key all', (M['key']==M['sanpier_key']).mean())
print('key==sanpier_key class3', (M.set_index('mid').loc[c3.index,'key']==M.set_index('mid').loc[c3.index,'sanpier_key']).mean())
# candidate key col: is it metric key (tautomer canon)? check tani_leader col presence
print('cols sample', [c for c in B.columns if c in ('key','src','stratum','tani_leader','tani_truth_DIAG')])
print(B.groupby('stratum').size().to_dict())
# how many candidate rows per class3 mol
print('cand per mol class3', c3['n'].describe().to_dict())

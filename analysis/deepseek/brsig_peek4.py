import pandas as pd, numpy as np
W = 'analysis/deepseek/work/'
sp5 = pd.read_parquet(W + 'r5_spectra.parquet')
print('r5 spectra adducts:', sp5.adduct.value_counts().to_dict())
print('r5 queries with >1 spec:', int((sp5.key.value_counts() > 1).sum()))
print('r5 multi-spec key adduct sets:')
c = 0
for k, g in sp5.groupby('key'):
    if len(g) > 1:
        c += 1
        if c <= 6:
            print('  ', k, list(g.adduct), list(g.precursor_mz))
print('r5 n multi', c)
sp8 = pd.read_parquet(W + 'r8_tims_spectra.parquet')
print('r8 spectra adducts:', sp8.adduct.value_counts().to_dict())
print('r8 CE dist:', sp8.collision_energy_ev.value_counts().to_dict())
print('r8 queries with >1 spec:', int((sp8.key.value_counts() > 1).sum()))
s8n = pd.read_pickle(W + 'r8_null300.pkl')
q8 = pd.read_parquet(W + 'r8_tims_queries.parquet')
s8 = pd.read_pickle(W + 'r8_tims_scores_300.pkl')
qk_null = set(str(r['qk']) for r in s8n['rows'])
qk_300 = set(str(r['qk']) for r in s8['rows'])
q8k = set(str(k) for k in q8.key)
print('r8_null300 qks in r8 queries:', len(qk_null & q8k), 'of', len(qk_null))
print('r8_300 qks in r8 queries:', len(qk_300 & q8k), 'of', len(qk_300))
q5 = pd.read_parquet(W + 'r5_queries2.parquet')
s5 = pd.read_pickle(W + 'r5_scores_300.pkl')
s5e = pd.read_pickle(W + 'r5_scores_300_extra.pkl')
k150 = set(open(W + 'r5_keys150.txt').read().split())
print('r5_scores_300 qk in k150:', sum(1 for r in s5['rows'] if str(r['qk']) in k150), '/', len(s5['rows']))
kx = set(open(W + 'r5_keys_extra.txt').read().split())
print('extra qk in keys_extra:', sum(1 for r in s5e['rows'] if str(r['qk']) in kx), '/', len(s5e['rows']))
# truth mapping: truth_skey in keys?
hit = 0
for r in s5['rows']:
    q = q5[q5.key == str(r['qk'])]
    t = str(q.truth_skey.iloc[0])
    hit += int(t in [str(x) for x in r['keys'][:300]])
print('r5 truth-in-scored-prefix:', hit, '/', len(s5['rows']))
r0 = s5['rows'][0]
print('r5 keys[0]', r0['keys'][0], 'smiles[0]', r0['smiles'][0][:50])

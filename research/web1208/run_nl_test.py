# local smoke test of research/web1208/nl_cell.py on the p531s commit's frozen lists (lib guard off to force the path)
import json, os, time
import pandas as pd
R = 'C:/Users/adity/Downloads/Enveda'; W = R + '/work/nl_test'
ev = pd.read_parquet(R + '/work/runlogs/p531s/frozen_candidate_evidence.parquet').sort_values(['molecule_id', 'baseline_rank'])
L = ev.groupby('molecule_id').smiles.apply(list)
sub = pd.DataFrame(dict(molecule_id=L.index, smiles=[';'.join(x) for x in L]))
# make list 0 lead with a structure in no database, to check one fire
sub.loc[0, 'smiles'] = 'CCCCCCCCCCCCCCCCCCCCCCC(=O)OC(C)(C)CCCCCCCCN' + ';' + sub.loc[0, 'smiles']
sub.to_csv(W + '/submission.csv', index=False)
nb = json.load(open(R + '/kaggle/p531s/casmi26-p531s.ipynb', encoding='utf8'))
s41 = ''.join(nb['cells'][41]['source'])
g = dict(_c2o=os, _c2pd=pd, IS_RERUN=True, NL_POOL_ROOT=R + '/ext')
for name in ('_c2_chem', '_c2_libmax'):
    i = s41.index('def ' + name); j = s41.find('\ndef ', i + 5); exec(s41[i:j], g)
src = open(R + '/research/web1208/nl_cell.py', encoding='utf8').read().rsplit('\n_nl_run(', 1)[0]
exec(src, g)
g['NL_LIB_GUARD'] = 2.0
a = g['_nl_run'](W, g)
print(a.get('fired'))
new = pd.read_csv(W + '/submission.csv'); old = pd.read_csv(W + '/submission_before_nl.csv') if os.path.exists(W + '/submission_before_nl.csv') else None
if old is not None:
    d = (new.smiles != old.smiles); print('changed rows', d.sum(), 'same sets', all(sorted(a.split(';')) == sorted(b.split(';')) for a, b in zip(new.smiles, old.smiles)))

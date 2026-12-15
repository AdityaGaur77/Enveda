import os, importlib.util, numpy as np, pandas as pd, sys
ROOT = r'C:\Users\adity\Downloads\Enveda'
FRAG = os.path.join(ROOT, 'analysis', 'hardbench', 'vendor', 'frag_rescore.py')
spec = importlib.util.spec_from_file_location('frag_rescore', FRAG)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
print('HAVE_NUMBA', getattr(m, 'HAVE_NUMBA', 'missing'))
print('DEFAULT_CFG', m.DEFAULT_CFG)
HB = os.path.join(ROOT, 'work', 'hardbench')
SP = pd.read_parquet(os.path.join(HB, 'bench_hard_spectra.parquet'))
row = SP.iloc[0]
print(row.mid, row.adduct, row['mode'], row.prec, len(row.mz), len(row.it))
spectra = [dict(mz=np.asarray(row.mz, float), it=np.asarray(row.it, float), adduct=row.adduct,
                prec=float(row.prec), mode=1 if row['mode'] == 'positive' else -1)]
smis = ['CCO', 'c1ccccc1O', 'CC(=O)Oc1ccccc1C(=O)O']
print('levels', m.fragment_levels(smis[2])[:2])
print('score', m.score_molecule(spectra, smis, cfg=None, cache={}))
print('score base', m.score_molecule(spectra, smis, cfg=m.BASELINE_CFG, cache={}))

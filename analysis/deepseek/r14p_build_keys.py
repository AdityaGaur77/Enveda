import pandas as pd, os, numpy as np
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
m = pd.read_pickle(os.path.join(W, 'r14p_lotus_meta.pkl'))
m['ik14'] = m['structure_inchikey'].str[:14]
dom = m['organism_taxonomy_01domain'].fillna('')
king = m['organism_taxonomy_02kingdom'].fillna('')
phyl = m['organism_taxonomy_03phylum'].fillna('')
m['is_plant'] = king.eq('Archaeplastida')
m['is_land'] = phyl.eq('Streptophyta')
m['is_fungi'] = king.eq('Fungi')
m['is_meta'] = king.eq('Metazoa')
m['is_bact'] = dom.eq('Bacteria')
m['is_arch'] = dom.eq('Archaea')
g = m.groupby('ik14').agg(n_org=('organism_name', 'nunique'),
                          n_plant=('is_plant', 'sum'),
                          n_land=('is_land', 'sum'),
                          n_fungi=('is_fungi', 'sum'),
                          n_meta=('is_meta', 'sum'),
                          n_bact=('is_bact', 'sum'),
                          pathway=('structure_taxonomy_npclassifier_01pathway', 'first'),
                          superclass=('structure_taxonomy_npclassifier_02superclass', 'first'),
                          formula=('structure_molecular_formula', 'first'),
                          smiles=('structure_smiles', 'first'))
g['plant_any'] = g['n_plant'] > 0
g['nonplant_only'] = (g[['n_fungi','n_meta','n_bact']].sum(axis=1) > 0) & ~g['plant_any']
print(g.shape)
print('plant_any', int(g.plant_any.sum()), 'nonplant_only', int(g.nonplant_only.sum()))
print(g[g.plant_any].head())
print()
print('plant-only keys by pathway:')
print(g[g.plant_any]['pathway'].value_counts().head(10))
print()
print('nonplant-only keys by pathway:')
print(g[g.nonplant_only]['pathway'].value_counts().head(10))
print()
print('keys present in both (plant+nonplant):', int(((g.n_plant>0)&(g[['n_fungi','n_meta','n_bact']].sum(axis=1)>0)).sum()))
g.to_parquet(os.path.join(W, 'r14p_lotus_keys.parquet'))
print('saved')

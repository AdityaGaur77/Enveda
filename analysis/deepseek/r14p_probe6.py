import pandas as pd, os
pb=r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'
d=pd.read_parquet(os.path.join(pb,'pubchem_candidates.parquet'))
print(d.shape); print(d.columns.tolist()); print(d.dtypes)
print(d.head(4).to_string()[:2500])
print()
print('molecules', d.molecule.nunique())
print('is_truth', int(d.is_truth.sum()), 'in_pool', int(d.in_pool.sum()))
for c in ['is_truth','in_pool']:
    print(c, d[c].value_counts(dropna=False).to_dict())

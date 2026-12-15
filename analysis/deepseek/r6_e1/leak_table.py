"""Leak table: which scorer saw which molecules (panel vs sanpier manifest)."""
import collections
import pandas as pd

ROOT = r'C:/Users/adity/Downloads/Enveda'
panel = pd.read_parquet(f'{ROOT}/ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark/panel.parquet')
mo = pd.read_parquet(f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1/molecules.parquet')
split = dict(zip(mo.key, mo.split))
pk = [str(x) for x in panel.molecule]
print('panel molecules:', len(pk))
print('in sanpier manifest:', collections.Counter(split.get(k, 'ABSENT') for k in pk))

import pandas as pd, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
t = pd.read_parquet(R/'data/train.parquet')
print('train', t.shape)
print('cols', list(t.columns))
print(t['ingest_lib'].value_counts().head(15).to_string())
nat = pd.read_parquet(R/'analysis/deepseek/p524_kaggle_out/natural_product_knowledge_table/natural_products.parquet')
print('\nnat rows', len(nat), 'unique ik14', nat.ik14.nunique())
print('in_lotus', nat.in_lotus.sum(), 'in_npatlas', nat.in_npatlas.sum())
print('neither', ((~nat.in_lotus)&(~nat.in_npatlas)).sum())
print('neither & in_casmi_pool', ((~nat.in_lotus)&(~nat.in_npatlas)&nat.in_casmi_pool).sum())
print('ik14!=scorer_key', (nat.ik14!=nat.scorer_key).sum())
pm = pd.read_parquet(R/'ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet')
print('\npool src counts'); print(pm.src.value_counts().to_string())
print('pool unique key', pm.key.nunique(), 'src>=2', (pm.src>=2).sum())

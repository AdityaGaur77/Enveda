"""AN_GEN probe 4: pool key convention + how run_reach mapped bench keys to pool smiles."""
import pandas as pd
from pathlib import Path

root = Path(r'C:\Users\adity\Downloads\Enveda')
pool = pd.read_parquet(root / 'ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles'])
print(pool.head(3).to_string())
print('pool key sample lengths', pool.key.astype(str).str.len().value_counts().to_dict())

pop = pd.read_parquet(root / 'analysis/deepseek/work/big_depth_population.parquet')
print('bench key sample', pop.key.iloc[0], 'sanpier', pop.sanpier_key.iloc[0])

# how did big_class3's run_reach map? check its source
src = (root / 'analysis/deepseek/out_class3/run_reach.py')
if not src.exists():
    for p in (root / 'analysis/deepseek/out_class3').glob('*.py'):
        print('out_class3 py:', p.name)
else:
    text = src.read_text(encoding='utf-8', errors='ignore')
    print(text[:2000])

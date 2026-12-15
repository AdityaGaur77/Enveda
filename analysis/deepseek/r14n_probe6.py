import pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parents[2]
for f in ['analysis/deepseek/p524_kaggle_out/natural_product_knowledge_table/natural_products.parquet',
          'ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet',
          'work/out_v69-fair0/rank_rows.parquet','work/out_v69-fair0/sim_truth.csv','work/out_v69-fair0/sim_ranks.csv']:
    p=R/f
    try:
        d=pd.read_csv(p) if p.suffix=='.csv' else pd.read_parquet(p)
        print('==',f,d.shape); print(list(d.columns)); print(d.head(3).to_string()[:700])
    except Exception as e: print(f,'ERR',repr(e)[:150])
    print()

import pandas as pd, numpy as np, pickle, json, os, sys
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 60)
W = 'analysis/deepseek/work/'

for f in ['r5_pool_cands.parquet','r5_pool_cands_tims.parquet','r8_tims_queries.parquet',
          'r5_queries.parquet','r5_clean150.parquet','web1208_coco_cands.parquet',
          'web1208_np_cands.parquet','r8_tims_held_meta.parquet']:
    p = W+f
    if not os.path.exists(p):
        print('MISSING', f); continue
    d = pd.read_parquet(p)
    print('\n===', f, d.shape)
    print(list(d.columns))
    print(d.head(3).to_string())

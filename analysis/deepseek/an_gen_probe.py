import pandas as pd
from pathlib import Path
root=Path(r'C:\Users\adity\Downloads\Enveda')
for p in [root/'work/graft/panel_products_hidden.parquet',root/'work/graft/panel_products_sibling.parquet',root/'work/graft/panel2_products_exact5.parquet',root/'analysis/deepseek/work/big_depth_population.parquet',root/'analysis/deepseek/work/analog_deployed_neighbors.parquet',root/'analysis/deepseek/work/an_cold_enveda_neighbors.parquet',root/'analysis/deepseek/work/an_cold2_neighbors.parquet']:
    print('\nFILE',p)
    d=pd.read_parquet(p)
    print('shape',d.shape)
    print('columns',d.columns.tolist())
    print(d.head(2).to_string())

import json
b=json.load(open(root/'work/isobench/bench.json'))
print('\nBENCH',len(b))
for x in b[:3]:
    print(x.keys()); print({k:x[k] for k in x if k not in ('cands','spectra')}); print('cands',len(x.get('cands',[])),x.get('cands',[])[:1])

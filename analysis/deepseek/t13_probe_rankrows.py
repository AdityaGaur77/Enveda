import pandas as pd
from pathlib import Path
R = Path(r'C:/Users/adity/Downloads/Enveda')
for k in (0, 1, 2):
    p = R / f'work/out_v69-fair{k}/rank_rows.parquet'
    d = pd.read_parquet(p)
    print(k, d.shape, list(d.columns))
    print(d.head(3).to_string()[:1500])
    print()

import pandas as pd
q=pd.read_parquet(r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/r10_sanval_queries.parquet')
sp=pd.read_parquet(r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/r10_sanval_spectra.parquet')
q=q[q['jnliang_status']=='excluded_scaffold'].copy()
sp=sp[sp['key'].isin(set(q['key']))]
q.to_parquet(r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/r10_sanval_queries.parquet', index=False)
sp.to_parquet(r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/r10_sanval_spectra.parquet', index=False)
print(len(q), len(sp), q['jnliang_status'].value_counts().to_dict())

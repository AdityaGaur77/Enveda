import pyarrow.parquet as pq
pf=pq.ParquetFile(r'C:\Users\adity\Downloads\Enveda\data\train.parquet')
print(pf.schema.names)
# also look at r5 spectra
import pandas as pd, os
p=r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\r5_spectra.parquet'
if os.path.exists(p):
    s=pd.read_parquet(p)
    print('r5_spectra cols', s.columns.tolist())
    print(s.head(1).to_dict('records'))

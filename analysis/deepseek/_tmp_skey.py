import pandas as pd
p=r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\r5_pool_cands_tims.parquet'
df=pd.read_parquet(p)
print(df.columns.tolist())
print(df.head(1).to_dict('records'))
# also check what r5_score expects
s=open(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\r8_score.py').read()
print('skey' in s, 'ck' in s)

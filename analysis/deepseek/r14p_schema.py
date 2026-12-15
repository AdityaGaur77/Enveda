import pyarrow.parquet as pq, os
D = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\p524_kaggle_out\natural_product_knowledge_table'
for f in sorted(os.listdir(D)):
    p = os.path.join(D, f)
    print(f, round(os.path.getsize(p) / 1e6, 2), 'MB')
    if f.endswith('.parquet'):
        print('   ', pq.read_schema(p).names)

import pyarrow.parquet as pq
pf=pq.ParquetFile(r'C:\Users\adity\Downloads\Enveda\data\train.parquet')
names=pf.schema.names
print(names)
# find mz/intensity cols
for n in names:
    if 'mz' in n.lower() or 'intens' in n.lower() or 'pol' in n.lower() or 'ion' in n.lower():
        print('COL:', n)

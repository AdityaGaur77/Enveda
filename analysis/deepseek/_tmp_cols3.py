import pyarrow.parquet as pq
pf=pq.ParquetFile(r'C:\Users\adity\Downloads\Enveda\data\train.parquet')
for i,n in enumerate(pf.schema.names):
    print(i, repr(n))
# also read one row group small
df = pf.read_row_group(0, columns=None).to_pandas()
print('cols', df.columns.tolist())
print(df.head(1)[['inchikey14','instrument_type','ingest_lib','adduct','ionization_mode','precursor_mz']].to_dict('records'))
# find mz-like
for c in df.columns:
    if 'mz' in c.lower() or 'intens' in c.lower() or 'ms2' in c.lower():
        v=df[c].iloc[0]
        print('PEAKCOL', c, type(v), getattr(v,'__len__',lambda:0)())

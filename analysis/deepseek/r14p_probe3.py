import pandas as pd, gzip, json, os
base = r'C:\Users\adity\Downloads\Enveda\ext'
p = os.path.join(base, 'lotus', '230106_frozen_metadata.csv.gz')
with gzip.open(p, 'rt', encoding='utf-8', errors='replace') as f:
    hdr = f.readline()
    rows = [f.readline() for _ in range(4)]
cols = hdr.strip().split(',')
print('ncols', len(cols))
for i, c in enumerate(cols):
    print(i, c)
print('--- sample ---')
for r in rows:
    print(r[:400].strip())
print()
d = pd.read_parquet(os.path.join(base, 'lotus', 'lotus_ik14_counts.parquet'))
print('lotus_ik14_counts', d.shape, d.columns.tolist())
print(d.head())
print(d.describe())

pb = os.path.join(base, 'dmitriigluzdov__casmi26-natural-product-panel-benchmark')
print(open(os.path.join(pb, 'README.md'), encoding='utf-8').read()[:3000])
pan = pd.read_parquet(os.path.join(pb, 'panel.parquet'))
print('panel', pan.shape, pan.columns.tolist())
print(pan.head(10).to_string()[:2000])

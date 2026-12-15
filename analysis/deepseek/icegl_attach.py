"""Report, per notebook folder, whether the ICEBERG/GLACIER datasets are attached and where the code looks."""
import glob
import io
import json
import os

ROOT = r'C:\Users\adity\Downloads\Enveda'
pats = ['kaggle/p514-*/kernel-metadata.json', 'kaggle/a511-nist/kernel-metadata.json']

for pat in pats:
    for p in sorted(glob.glob(os.path.join(ROOT, pat))):
        md = json.load(io.open(p, encoding='utf-8'))
        ds = md.get('dataset_sources', [])
        ice = [d for d in ds if 'iceberg' in d or 'glacier' in d or 'v4g' in d]
        print(os.path.relpath(p, ROOT))
        print('   id          ', md.get('id'))
        print('   ice/gl/v4g  ', ice)
        print('   n_datasets  ', len(ds))
        print('   gpu/internet', md.get('enable_gpu'), md.get('enable_internet'))

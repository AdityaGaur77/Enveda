import numpy as np, pandas as pd, importlib.util, os, sys, types
ROOT = r'C:/Users/adity/Downloads/Enveda'
POOL = f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool'
SAN = f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1'
fp = np.load(f'{POOL}/pool_fp.npy', mmap_mode='r')
P = pd.read_parquet(f'{POOL}/pool_meta.parquet', columns=['smiles', 'smiles'])
P = pd.read_parquet(f'{POOL}/pool_meta.parquet')
row = fp[1000]
print('row1000 nonzero bytes', int((row > 0).sum()), 'of', row.shape[0])
b = np.unpackbits(row)
print('unpacked len', len(b), 'popcount', int(b.sum()))
fb = np.load(f'{POOL}/fp_bits.npy')
print('fp_bits min max', fb.min(), fb.max(), 'unique', len(np.unique(fb)))
# sanpier features
pk = types.ModuleType('_pr'); pk.__path__ = [SAN]; sys.modules['_pr'] = pk
for n in ('features',):
    sp = importlib.util.spec_from_file_location('_pr.' + n, os.path.join(SAN, n + '.py'))
    m = importlib.util.module_from_spec(sp); sys.modules[sp.name] = m; sp.loader.exec_module(m)
feat = sys.modules['_pr.features']
smi = P.smiles.values[1000]
k, _, form, _, f2048 = feat.structure(smi, 2048)
print('smi', smi, 'key', k, 'form', form, 'fp popcount', int(f2048.sum()))
# compare with first 2048 unpacked bits
b2 = b[:2048]
print('match first2048', int((b2.astype(int) != f2048.astype(int)).sum()) == 0, 'diff', int((b2 != f2048.astype(np.uint8)).sum()))
# maybe bits are stored as flat indices; test membership
print('intersect bits?', len(np.intersect1d(fb, np.where(f2048)[0])))

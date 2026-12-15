import numpy as np
m = np.load('ext/ahmedberatozer__casmi26-pubchem-tier/pc_mass.npy', mmap_mode='r')
o = np.load('ext/ahmedberatozer__casmi26-pubchem-tier/pc_off.npy', mmap_mode='r')
s = np.load('ext/ahmedberatozer__casmi26-pubchem-tier/pc_smiles.npy', mmap_mode='r')
print('mass', m.shape, m.dtype, m[:6], 'sorted?', bool(np.all(np.diff(m[:100000]) >= 0)))
print('off', o.shape, o.dtype, o[:10], 'max', o.max() if len(o)<20 else '')
print('off[:20]', o[:20])
print('smiles', s.shape, s.dtype, repr(s[0]), repr(s[1]))
print('mass range', float(m[0]), float(m[-1]))
# how many rows within +-10ppm of 300.1234?
for M in (300.1234, 450.2, 700.4):
    lo = np.searchsorted(m, M*(1-1e-5)); hi = np.searchsorted(m, M*(1+1e-5))
    print(f'M={M}: window rows {hi-lo}')

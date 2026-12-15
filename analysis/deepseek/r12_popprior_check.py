"""Does cell_14's _load_pop_prior survive a pool_popularity.csv that lacks
'src_spectral_library' / 'src_natural_product'?

cell_14_dec0.py:17-22 builds
    cols = ['inchikey14','pop','src_spectral_library','np_coconut','np_lotus','src_natural_product']
    cols = [c for c in cols if c in _hdr] or None
    ...
    spec_map = dict(zip(p_df['inchikey14'], p_df.get('src_spectral_library', 0)))
If 'src_spectral_library' is absent, p_df.get(...) returns the scalar 0 and
dict(zip(keys, 0)) raises -> the whole try block dies -> neutral prior.
"""
import pandas as pd

p = r'ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/pool_popularity.csv'
_hdr = pd.read_csv(p, nrows=0).columns.tolist()
cols = ['inchikey14', 'pop', 'src_spectral_library', 'np_coconut', 'np_lotus', 'src_natural_product']
cols = [c for c in cols if c in _hdr] or None
print('header :', _hdr)
print('used   :', cols)
p_df = pd.read_csv(p, usecols=cols, nrows=200)
try:
    spec_map = dict(zip(p_df['inchikey14'], p_df.get('src_spectral_library', 0)))
    print('spec_map built, n =', len(spec_map), 'any nonzero =', any(spec_map.values()))
except Exception as e:
    print('spec_map FAILED ->', repr(e))
    print('=> _load_pop_prior would take the except branch and return NEUTRAL prior '
          '(pop_map, spec_map, np_map all empty except the later LOTUS augmentation).')

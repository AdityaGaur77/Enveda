import pickle
import numpy as np
from pathlib import Path

W = Path('analysis/deepseek/work')
d = pickle.load(open(W / 'brsig_feats_ice.pkl', 'rb'))
g = pickle.load(open(W / 'brsig_feats_gl.pkl', 'rb'))
k0 = next(iter(d))
c0 = next(iter(d[k0]))
print('inner keys ice:', {k: v for k, v in d[k0][c0].items()})
print('inner keys gl :', {k: v for k, v in g[k0][c0].items()})
print('n cands', len(d[k0]))

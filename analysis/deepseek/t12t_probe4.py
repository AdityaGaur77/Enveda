import pickle
import numpy as np
from pathlib import Path

W = Path('analysis/deepseek/work')
for f in ('brsig_feats_ice.pkl', 'brsig_feats_gl.pkl'):
    d = pickle.load(open(W / f, 'rb'))
    print('=' * 15, f, type(d).__name__, len(d))
    k0 = next(iter(d))
    print('key', k0, type(d[k0]).__name__)
    v = d[k0]
    if isinstance(v, dict):
        for kk, vv in list(v.items())[:12]:
            print(' ', kk, type(vv).__name__, np.shape(vv) if hasattr(vv, '__len__') else vv)
        # find a candidate-level entry
        print(' keys:', list(v.keys())[:30])

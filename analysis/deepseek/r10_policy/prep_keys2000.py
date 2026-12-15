"""R10_POLICY prep 2: tc-keys for the r8_full (depth-2000) candidate smiles missing from the cache."""
import io
import json
import sys
from multiprocessing import Pool

import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
REPO = r'C:\Users\adity\Downloads\Enveda'
HERE = REPO + r'\analysis\deepseek\r10_policy'
W = REPO + r'\analysis\deepseek\work'
OUT = HERE + r'\pool_tckeys.json'

tc = json.load(open(OUT))
rows = pd.read_pickle(W + r'\r8_full.pkl')['rows']
need = set()
for r in rows:
    need.update(str(s) for s in r['smiles'])
need = sorted(s for s in need if s not in tc)
print('already keyed:', len(tc), '| to key:', len(need), flush=True)

_g = {}


def _init():
    sys.path.insert(0, REPO + r'\analysis\deepseek\r5bench')
    import r5bench_base as B
    _g['key'] = B.chem()[1]


def _job(chunk):
    return {s: _g['key'](s) for s in chunk}


if __name__ == '__main__':
    if need:
        with Pool(2, initializer=_init) as P:
            for d in P.map(_job, [need[i::2] for i in range(2)]):
                tc.update(d)
    n_none = sum(1 for v in tc.values() if v is None)
    json.dump(tc, open(OUT, 'w'))
    print('total keyed:', len(tc), 'None:', n_none, '-> wrote', OUT)

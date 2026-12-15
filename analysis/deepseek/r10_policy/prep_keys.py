"""R10_POLICY prep: tautomer-canonical InChIKey14 (= the board metric key) for every R5-query pool
candidate + truth smiles. Disk-backed via the shared r5bench keys_cache.json. 2 workers max."""
import io
import sys
from multiprocessing import Pool

import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
REPO = r'C:\Users\adity\Downloads\Enveda'
W = REPO + r'\analysis\deepseek\work'
OUT = REPO + r'\analysis\deepseek\r10_policy\pool_tckeys.json'

d300 = pd.read_pickle(W + r'\r5_scores_300.pkl')['rows']
q = pd.read_parquet(W + r'\r5_queries.parquet')
smis = set()
for r in d300:
    if len(r['keys']) < 26:
        continue                      # primary universe only
    smis.update(r['smiles'])
smis.update(q.smiles.astype(str))
smis = sorted(smis)
print('smiles to key:', len(smis), flush=True)

_global = {}


def _init():
    sys.path.insert(0, REPO + r'\analysis\deepseek\r5bench')
    import r5bench_base as B
    _global['formula'], _global['key'] = B.chem()


def _job(chunk):
    f, k = _global['formula'], _global['key']
    return {s: k(s) for s in chunk}


if __name__ == '__main__':
    chunks = [smis[i::2] for i in range(2)]
    with Pool(2, initializer=_init) as P:
        res = P.map(_job, chunks)
    merged = {}
    for d in res:
        merged.update(d)
    n_none = sum(1 for v in merged.values() if v is None)
    print('keyed:', len(merged), 'None:', n_none)
    json_out = OUT
    import json
    json.dump(merged, open(json_out, 'w'))
    print('wrote', json_out)

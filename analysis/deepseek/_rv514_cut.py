"""Exact K=50 cut cost on real generated rows: how many score_key calls before 50 kept."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
POOL = ROOT / 'ext/ahmedberatozer__casmi26-v2-pool'
OUT = ROOT / 'analysis/deepseek/work/vt2_review'
sys.path.insert(0, str(ROOT / 'ext/ahmedberatozer__casmi26-v4b-models/code'))

from casmi import chem

SRC = (OUT / 'p514_vt2_decoded.py').read_text(encoding='utf-8')
TARGETS = [('gnps:CAITUXPUHRQZLS', 262.1797), ('enveda-np-examples:AQCHWTWZEMGIFD', 365.0610)]


def build():
    def init_worker(*a, **k):
        pass

    def score_one(task):
        return task[0], None

    bits = np.load(POOL / 'fp_bits.npy')
    ns = dict(np=np, time=time, init_worker=init_worker, score_one=score_one,
              _W=dict(chem=chem, bits=bits, pool_keys=set(),
                      cfg=dict(ERR_LO=-3.0, ERR_HI=4.6, K=50)))
    exec(compile(SRC, 'p514_vt2', 'exec'), ns)
    ns['init_worker'](None, None, str(POOL / 'pool_meta.parquet'))
    return ns


def main():
    ns = build()
    W = ns['_W']
    pm = pd.read_parquet(POOL / 'pool_meta.parquet', columns=['key'])
    W['pool_keys'] = set(pm.key.values.tolist())
    print('pool keys', len(W['pool_keys']))
    z = np.random.default_rng(0).standard_normal(len(W['bits'])).astype(np.float32)
    for name, target in TARGETS:
        t0 = time.time()
        prods = ns['_vt2_products'](target, W['cfg'], t0 + ns['VT2_MAX_S'])
        gen = time.time() - t0
        seen = set()
        cand = []
        for i, smi in enumerate(prods):
            fp = chem.raw_fingerprint(smi)
            if fp is None:
                continue
            cand.append((float(fp[W['bits']].astype(np.float32) @ z), smi))
        # stable sort, products only (originals would add a handful)
        cand.sort(key=lambda x: -x[0])
        t = time.time()
        keep, seen, nk, npool, ndup = [], set(), 0, 0, 0
        for s, smi in cand:
            if len(keep) >= 50:
                break
            k = chem.score_key(smi)
            nk += 1
            if k is None:
                continue
            if k in seen:
                ndup += 1
                continue
            seen.add(k)
            if k in W['pool_keys']:
                npool += 1
                continue
            keep.append((s, smi, k))
        cut = time.time() - t
        print('%-34s rows=%5d gen=%6.1fs keys=%5d pool=%5d dup=%5d kept=%2d cut=%6.2fs total=%6.2fs'
              % (name, len(prods), gen, nk, npool, ndup, len(keep), cut, gen + cut), flush=True)


if __name__ == '__main__':
    main()

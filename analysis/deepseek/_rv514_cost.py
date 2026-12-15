"""Measure the real per-molecule cost split of the p514 vt2 wrapper: generation vs scoring vs keys."""
import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
POOL = ROOT / 'ext/ahmedberatozer__casmi26-v2-pool'
OUT = ROOT / 'analysis/deepseek/work/vt2_review'
sys.path.insert(0, str(ROOT / 'ext/ahmedberatozer__casmi26-v4b-models/code'))

from casmi import chem

SRC = (OUT / 'p514_vt2_decoded.py').read_text(encoding='utf-8')
TARGETS = [('synthetic', 379.099), ('gnps:CAITUXPUHRQZLS', 262.1797),
           ('enveda-np-examples:AQCHWTWZEMGIFD', 365.0610)]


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
    cfg = W['cfg']
    z = np.random.default_rng(0).standard_normal(len(W['bits'])).astype(np.float32)
    for name, target in TARGETS:
        t0 = time.time()
        prods = ns['_vt2_products'](target, cfg, t0 + ns['VT2_MAX_S'])
        gen = time.time() - t0
        n = len(prods)
        t1 = time.time()
        keep = []
        for smi in prods:
            fp = chem.raw_fingerprint(smi)
            if fp is None:
                continue
            _ = float(fp[W['bits']].astype(np.float32) @ z)
        fpsec = time.time() - t1
        t2 = time.time()
        nk = 0
        for smi in prods:
            k = chem.score_key(smi)
            nk += 1
            if nk >= 50:
                break
        ksec = time.time() - t2
        print('%-34s target=%.4f rows=%5d gen=%6.2fs fp=%6.2fs (%.2f ms/row) first50keys=%5.2fs total=%6.2fs'
              % (name, target, n, gen, fpsec, 1000 * fpsec / max(n, 1), ksec, gen + fpsec), flush=True)


if __name__ == '__main__':
    main()

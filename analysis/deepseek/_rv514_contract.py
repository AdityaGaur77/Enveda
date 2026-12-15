"""Independent contract test of the *decoded p514* vt2 payload (not patch_vt2.VT2_SRC)."""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
POOL = ROOT / 'ext/ahmedberatozer__casmi26-v2-pool'
OUT = ROOT / 'analysis/deepseek/work/vt2_review'
sys.path.insert(0, str(ROOT / 'ext/ahmedberatozer__casmi26-v4b-models/code'))

from casmi import chem

SRC = (OUT / 'p514_vt2_decoded.py').read_text(encoding='utf-8')

TOWER = ['CCO', 'c1ccccc1', 'CC(=O)O']
CAND = ['COc1ccc(-c2nc(CSc3nc(O)c4ccccc4n3)c(C)o2)cc1',
        'CNC(=O)Nc1cnc(N2CCCCC2C)c(C)c1',
        'CC(C)CC1C(=O)NC(Cc2ccccc2)C(=O)N1']
TARGET = 379.099


def make_record(n_window, s=None):
    n = len(CAND)
    s = s or [1.3, 0.7, 0.3]
    return dict(smiles=list(CAND), keys=[chem.score_key(x) for x in CAND],
                fz=[1.0, 0.5, 0.2], prior=[0.3, 0.2, 0.1], s=list(s),
                pc=[0, 1, 0], nb=[0.0, 0.0, 0.0], n_window=n_window,
                fz_mean=0.0, fz_sd=1.0, n_in_pool=0,
                tower_keys=[chem.score_key(x) for x in TOWER],
                tower_fz=[0.9, 0.4, 0.1], secs=1.0)


def build(n_window, s=None, break_pool=False, boom=False):
    rec = make_record(n_window, s)

    def init_worker(*a, **k):
        pass

    def score_one(task):
        if boom:
            raise RuntimeError('boom')
        return task[0], rec

    bits = np.load(POOL / 'fp_bits.npy')
    rng = np.random.default_rng(0)
    ns = dict(np=np, time=time, init_worker=init_worker, score_one=score_one,
              _W=dict(chem=chem, bits=bits, pool_keys=set(),
                      cfg=dict(ERR_LO=-3.0, ERR_HI=4.6, K=50)))
    exec(compile(SRC, 'p514_vt2', 'exec'), ns)
    task = ('test:mol', TARGET, rng.standard_normal(len(bits)).astype(np.float32), TOWER)
    return ns, rec, task


def main():
    ok = True

    print('== gate closed ==')
    ns, rec, task = build(10_000)
    mid, d = ns['score_one'](task)
    same = d is rec and 'vt2_rows' not in d
    print('  n_window=10000 same object, no vt2 keys:', same)
    ok &= same

    print('== gate open, real generation ==')
    t = time.time()
    ns, rec, task = build(1_500)
    ns['init_worker'](None, None, str(POOL / 'pool_meta.parquet'))
    W = ns['_W']
    print('  pool index rows', len(W['pv_mass']), 'build+call %.1fs' % (time.time() - t))
    before_smiles = list(rec['smiles'])
    before_order = [chem.score_key(x) for x in before_smiles]
    t = time.time()
    mid, d = ns['score_one'](task)
    print('  vt2_rows=%d vt2_secs=%.2f kept=%d wall=%.1fs'
          % (d['vt2_rows'], d['vt2_secs'], len(d['smiles']), time.time() - t))
    lens = {k: len(d[k]) for k in ('smiles', 'keys', 'fz', 'prior', 's', 'pc', 'nb')}
    flat = len(set(lens.values())) == 1
    uniq = len(set(d['keys'])) == len(d['keys'])
    finite = all(np.isfinite(d['s'])) and all(np.isfinite(d['prior']))
    desc = all(d['s'][i] >= d['s'][i + 1] for i in range(len(d['s']) - 1))
    print('  lengths equal', flat, lens, '| keys unique', uniq, '| finite', finite, '| desc', desc)
    # originals: relative order must be preserved among them
    pos = [d['keys'].index(k) for k in before_order if k in d['keys']]
    rel = all(pos[i] < pos[i + 1] for i in range(len(pos) - 1))
    print('  original candidates kept', len(pos), '/', len(before_order), '| relative order preserved', rel)
    print('  record mutated (expected if a 2-step row survived):', d is not rec)
    ok &= flat and uniq and finite and desc and rel

    print('== forced failure: pool index missing ==')
    ns, rec, task = build(1_500, break_pool=True)
    if 'pv_mass' in ns['_W']:
        ns['_W'].pop('pv_mass')
    before = list(rec['smiles'])
    mid, d = ns['score_one'](task)
    intact = d is rec and d['smiles'] == before and 'vt2_rows' not in d
    print('  untouched record returned:', intact)
    ok &= intact

    print('== original score_one raises (runner-level fail closed) ==')
    ns, rec, task = build(1_500, boom=True)
    try:
        ns['score_one'](task)
        print('  FAIL: exception swallowed inside wrapper (would hide a base failure)')
        ok = False
    except RuntimeError:
        print('  exception propagates to vt_core.score_one_safe -> (mid, None): OK')

    print('== deadline already passed -> no generation ==')
    ns, rec, task = build(1_500)
    ns['init_worker'](None, None, str(POOL / 'pool_meta.parquet'))
    t = time.time()
    prods = ns['_vt2_products'](TARGET, ns['_W']['cfg'], time.time() - 1.0)
    print('  rows=%d wall=%.2fs' % (len(prods), time.time() - t))
    ok &= len(prods) == 0 and time.time() - t < 2.0

    print('== row cap enforced ==')
    ns, rec, task = build(1_500)
    ns['VT2_MAX_ROWS'] = 5
    ns['init_worker'](None, None, str(POOL / 'pool_meta.parquet'))
    prods = ns['_vt2_products'](TARGET, ns['_W']['cfg'], time.time() + 60)
    print('  rows=%d (cap 5)' % len(prods))
    ok &= len(prods) <= 5

    print('RESULT', 'OK' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())

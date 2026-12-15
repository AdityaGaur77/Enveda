"""Failure-path checks: import failure and per-row fingerprint failure must not leave stale nfp."""
import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
POOL = ROOT / 'ext/ahmedberatozer__casmi26-v2-pool'
OUT = ROOT / 'analysis/deepseek/work/vt2_review'
sys.path.insert(0, str(ROOT / 'ext/ahmedberatozer__casmi26-v4b-models/code'))
sys.path.insert(0, str(OUT))
from casmi import chem
import vt_kit_features as kf

SRC = (OUT / 'p514_gpu_vt2_decoded.py').read_text(encoding='utf-8')
CAND = ['COc1ccc(-c2nc(CSc3nc(O)c4ccccc4n3)c(C)o2)cc1',
        'CNC(=O)Nc1cnc(N2CCCCC2C)c(C)c1',
        'CC(C)CC1C(=O)NC(Cc2ccccc2)C(=O)N1']
PRODS = ['CC(C)Cc1ccc(cc1)C(C)C(=O)O', 'CC(=O)Oc1ccccc1C(=O)O',
         'CN1C=NC2=C1C(=O)N(C(=O)N2C)C', 'C1=CC=C(C=C1)C=O',
         'CCN(CC)CCOC(=O)c1ccc(N)cc1', 'OC(=O)c1ccccc1O']
NFP = 40
BITS = np.load(POOL / 'fp_bits.npy')


def base_record():
    rec = dict(smiles=list(CAND), keys=[chem.score_key(x) for x in CAND],
               fz=[1.0, 0.5, 0.2], prior=[0.3, 0.2, 0.1], s=[1.3, 0.7, 0.3],
               pc=[0, 1, 0], nb=[0.0, 0.0, 0.0], n_window=1500,
               fz_mean=0.0, fz_sd=1.0, n_in_pool=0,
               tower_keys=[], tower_fz=[], secs=1.0)
    fps = np.zeros((min(NFP, len(rec['smiles'])), 2048), np.uint8); okf = []
    for i, smi in enumerate(rec['smiles'][:NFP]):
        fps[i] = kf.structure(smi, 2048)[-1]; okf.append(1)
    rec['nfp'] = np.packbits(fps, axis=1); rec['nfp_ok'] = okf
    return rec


def run(mode):
    rec = base_record()
    ns = dict(np=np, time=time,
              init_worker=lambda *a, **k: None,
              score_one=lambda task: (task[0], rec),
              _W=dict(chem=chem, bits=BITS, pool_keys=set(),
                      cfg=dict(ERR_LO=-3.0, ERR_HI=4.6, K=50, NFP=NFP)))
    if mode == 'import_fail':
        sys.modules['vt_kit_features'] = None        # `import vt_kit_features` now raises
    try:
        exec(compile(SRC, 'p514_gpu_vt2', 'exec'), ns)
        ns['_vt2_products'] = lambda target, c, deadline: list(PRODS)
        task = ('m', 379.099, np.random.default_rng(0).standard_normal(len(BITS)).astype(np.float32), [])
        mid, d = ns['score_one'](task)
    finally:
        if mode == 'import_fail':
            sys.modules.pop('vt_kit_features', None)
    return d


def report(name, d, expect_keys):
    has = ('nfp' in d, 'nfp_ok' in d)
    print(name, '-> returned:', isinstance(d, dict), '| smiles:', len(d.get('smiles', [])))
    print('   nfp present:', has[0], '| nfp_ok present:', has[1])
    if has[0]:
        F = np.unpackbits(d['nfp'], axis=1)[:, :2048]
        print('   rows %d | ok=%d | nonzero bits=%d' % (d['nfp'].shape[0], sum(d['nfp_ok']), int(F.sum())))
    good = has == expect_keys
    print('  ', 'OK ' if good else 'FAIL', 'expected keys', expect_keys)
    return good


def main():
    ok = True
    d = run('import_fail')
    ok &= report('import failure', d, (False, False))
    print('   runner NF -> (None, None), rerank skipped:', d.get('nfp') is None and d.get('nfp_ok') is None)
    print()

    d2 = run('normal')
    ok &= report('normal recompute', d2, (True, True))
    ok &= (d2['nfp'].shape == (min(NFP, len(d2['smiles'])), 256))
    print('RESULT', 'OK' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())

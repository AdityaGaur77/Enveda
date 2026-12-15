"""Dynamic check of the NEW nfp block: format, alignment, and neural_rerank compatibility."""
import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
POOL = ROOT / 'ext/ahmedberatozer__casmi26-v2-pool'
OUT = ROOT / 'analysis/deepseek/work/vt2_review'
sys.path.insert(0, str(ROOT / 'ext/ahmedberatozer__casmi26-v4b-models/code'))
sys.path.insert(0, str(OUT))          # vt_kit_features.py lives here (identical to the embedded one)

from casmi import chem
import vt_kit_features as kf

SRC = (OUT / 'p514_gpu_vt2_decoded.py').read_text(encoding='utf-8')
TOWER = ['CCO', 'c1ccccc1', 'CC(=O)O']
CAND = ['COc1ccc(-c2nc(CSc3nc(O)c4ccccc4n3)c(C)o2)cc1',
        'CNC(=O)Nc1cnc(N2CCCCC2C)c(C)c1',
        'CC(C)CC1C(=O)NC(Cc2ccccc2)C(=O)N1']
PRODS = ['CC(C)Cc1ccc(cc1)C(C)C(=O)O', 'CC(=O)Oc1ccccc1C(=O)O',
         'CN1C=NC2=C1C(=O)N(C(=O)N2C)C', 'C1=CC=C(C=C1)C=O',
         'CCN(CC)CCOC(=O)c1ccc(N)cc1', 'OC(=O)c1ccccc1O']
NFP = 40


def base_record():
    """Build a record exactly like vt_core.score_one does, including its nfp/nfp_ok."""
    rec = dict(smiles=list(CAND), keys=[chem.score_key(x) for x in CAND],
               fz=[1.0, 0.5, 0.2], prior=[0.3, 0.2, 0.1], s=[1.3, 0.7, 0.3],
               pc=[0, 1, 0], nb=[0.0, 0.0, 0.0], n_window=1500,
               fz_mean=0.0, fz_sd=1.0, n_in_pool=0,
               tower_keys=[chem.score_key(x) for x in TOWER], tower_fz=[0.9, 0.4, 0.1], secs=1.0)
    fps = np.zeros((min(NFP, len(rec['smiles'])), 2048), np.uint8); okf = []
    for i, smi in enumerate(rec['smiles'][:NFP]):
        try:
            fps[i] = kf.structure(smi, 2048)[-1]; okf.append(1)
        except Exception:
            okf.append(0)
    rec['nfp'] = np.packbits(fps, axis=1); rec['nfp_ok'] = okf
    return rec


def build():
    rec = base_record()

    def init_worker(*a, **k):
        pass

    def score_one(task):
        return task[0], rec

    bits = np.load(POOL / 'fp_bits.npy')
    ns = dict(np=np, time=time, init_worker=init_worker, score_one=score_one,
              _W=dict(chem=chem, bits=bits, pool_keys=set(),
                      cfg=dict(ERR_LO=-3.0, ERR_HI=4.6, K=50, NFP=NFP)))
    exec(compile(SRC, 'p514_gpu_vt2', 'exec'), ns)
    ns['_vt2_products'] = lambda target, c, deadline: list(PRODS)   # bypass generation
    task = ('test:mol', 379.099, np.random.default_rng(0).standard_normal(len(bits)).astype(np.float32), TOWER)
    return ns, rec, task


def main():
    ok = True
    ns, rec, task = build()
    old_rows = rec['nfp'].shape[0]
    old_ok = len(rec['nfp_ok'])
    print('base-format record: nfp rows %d, nfp_ok %d, smiles %d' % (old_rows, old_ok, len(rec['smiles'])))

    mid, d = ns['score_one'](task)
    n = len(d['smiles'])
    rows = d['nfp'].shape[0]
    print('after rewrite: smiles %d, nfp rows %d, nfp_ok %d, packbits cols %d, unpackbits %s'
          % (n, rows, len(d['nfp_ok']), d['nfp'].shape[1], np.unpackbits(d['nfp'], axis=1)[:, :2048].shape))
    checks = {
        'rows == min(NFP, len(smiles))': rows == min(NFP, n),
        'nfp_ok length == rows': len(d['nfp_ok']) == rows,
        'packbits cols == 256': d['nfp'].shape[1] == 256,
        'unpackbits cols == 2048': np.unpackbits(d['nfp'], axis=1).shape[1] == 2048,
        'rows changed vs base (rewrite happened)': rows != old_rows,
    }
    # row i must be the fingerprint of new smiles[i]
    F = np.unpackbits(d['nfp'], axis=1)[:, :2048]
    match = []
    for i, smi in enumerate(d['smiles'][:rows]):
        ref = kf.structure(smi, 2048)[-1]
        match.append(bool(np.array_equal(F[i], ref)))
    checks['row i == fingerprint(new smiles[i])'] = all(match)
    for k, v in checks.items():
        print(' ', 'OK ' if v else 'FAIL', k)
        ok &= v

    # the runner path: NF -> F -> neural_rerank with scores of len == rows
    import importlib.util
    spec = importlib.util.spec_from_file_location('vc', OUT / 'vt_core.py')
    vc = importlib.util.module_from_spec(spec); spec.loader.exec_module(vc)
    scores = [np.linspace(0.0, 1.0, rows)]
    try:
        vc.neural_rerank(d, scores, [0.65], 40)
        aligned = len(d['sn']) == min(40, n)
        print('  neural_rerank with %d scores x %d candidates: OK, sn length %d' % (rows, n, len(d['sn'])))
        ok &= aligned
    except Exception as e:
        print('  neural_rerank FAILED:', type(e).__name__, e)
        ok = False

    print('RESULT', 'OK' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())

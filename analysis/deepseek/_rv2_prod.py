"""Production-shape check: 50-product rewrite -> nfp 40 rows, rerank n=40; cell order/size checks."""
import json, os, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
POOL = ROOT / 'ext/ahmedberatozer__casmi26-v2-pool'
OUT = ROOT / 'analysis/deepseek/work/vt2_review'
sys.path.insert(0, str(ROOT / 'ext/ahmedberatozer__casmi26-v4b-models/code'))
sys.path.insert(0, str(OUT))
from casmi import chem
import vt_kit_features as kf

SRC = (OUT / 'p514_gpu_vt2_decoded.py').read_text(encoding='utf-8')
NFP = 40

pm = pd.read_parquet(POOL / 'pool_meta.parquet', columns=['smiles'])
prods, seen = [], set()
for s in pm.smiles.values:
    if not isinstance(s, str) or not s or s in seen:
        continue
    if chem.raw_fingerprint(s) is None or chem.score_key(s) is None:
        continue
    seen.add(s); prods.append(s)
    if len(prods) >= 50:
        break
print('valid distinct products', len(prods))

CAND = ['COc1ccc(-c2nc(CSc3nc(O)c4ccccc4n3)c(C)o2)cc1',
        'CNC(=O)Nc1cnc(N2CCCCC2C)c(C)c1',
        'CC(C)CC1C(=O)NC(Cc2ccccc2)C(=O)N1']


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


rec = base_record()
def init_worker(*a, **k): pass
def score_one(task): return task[0], rec
bits = np.load(POOL / 'fp_bits.npy')
ns = dict(np=np, time=time, init_worker=init_worker, score_one=score_one,
          _W=dict(chem=chem, bits=bits, pool_keys=set(),
                  cfg=dict(ERR_LO=-3.0, ERR_HI=4.6, K=50, NFP=NFP)))
exec(compile(SRC, 'p514_gpu_vt2', 'exec'), ns)
ns['_vt2_products'] = lambda target, c, deadline: list(prods)
task = ('m', 379.099, np.random.default_rng(0).standard_normal(len(bits)).astype(np.float32), [])
mid, d = ns['score_one'](task)
n, rows = len(d['smiles']), d['nfp'].shape[0]
print('new smiles %d | nfp rows %d | okf %d | unpack %s' % (n, rows, len(d['nfp_ok']), np.unpackbits(d['nfp'], axis=1)[:, :2048].shape))
print('rows == min(40,n):', rows == min(40, n), '| okf == rows:', len(d['nfp_ok']) == rows)
F = np.unpackbits(d['nfp'], axis=1)[:, :2048]
print('row-wise fingerprint match:', all(np.array_equal(F[i], kf.structure(s, 2048)[-1]) for i, s in enumerate(d['smiles'][:rows])))
import importlib.util
spec = importlib.util.spec_from_file_location('vc', OUT / 'vt_core.py'); vc = importlib.util.module_from_spec(spec); spec.loader.exec_module(vc)
vc.neural_rerank(d, [np.linspace(0, 1, rows)], [0.65], 40)
print('rerank with %d scores x %d cands: sn %d' % (rows, n, len(d['sn'])))

# cell order in the GPU notebook
nb = json.load(open(ROOT / 'kaggle/p514-vt2/casmi26-p514-vt2.ipynb', encoding='utf-8'))
s = nb['cells'][27]['source']; s = s if isinstance(s, str) else ''.join(s)
print('cell 27: append before import:', s.index('_vt2f.write(_vt2_src)') < s.index('    import vt_core'))
print('notebook bytes:', (ROOT / 'kaggle/p514-vt2/casmi26-p514-vt2.ipynb').stat().st_size)

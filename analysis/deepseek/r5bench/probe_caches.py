import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5bench_base as B

import torch
torch.set_num_threads(8)
for _p in (r'C:\Users\adity\Downloads\Enveda\ext\jnliang__casmi26-scorer-v11-isomercross',
           r'C:\Users\adity\Downloads\Enveda\ext\jnliang__casmi26-scorer-v10-fwdfrag',
           r'C:\Users\adity\Downloads\Enveda\ext\jnliang__casmi26-scorer-v9-fwdfrag',
           r'C:\Users\adity\Downloads\Enveda\ext\jnliang__casmi26-scorer-v7-crossphys',
           r'C:\Users\adity\Downloads\Enveda\ext\jnliang__casmi26-scorer-v7-xinst'):
    if _p not in sys.path:
        sys.path.insert(0, _p)
print('A: importing kits', flush=True)
import magma_v2_kit as _mk
import v6_phys_kit as _v6k
print('B: kits imported', flush=True)

bench = B.load_bench()
sc, gl, _ftA = B.load_signals()
lists = B.baseline_lists(bench, sc, gl)
print('C: lists built', flush=True)

from rdkit import Chem as _Chem, RDLogger as _RDLogger
import numpy as np
_RDLogger.DisableLog('rdApp.*')

C = dict(gcache={}, fcache={}, fcache255={}, fcache256={}, fcache191={}, elcache={}, ftcache={})
C['dummy_g'] = _v6k.smiles_to_graph('C', max_atoms=96)
print('D: dummy graph ok', flush=True)

t0 = time.time()
n = 0
for mid, L in lists.items():
    for _s in L['top25']:
        if _s not in C['fcache']:
            _fi = _mk.enumerate_cleavage_v2(str(_s), return_masks=True)
            C['fcache'][_s] = _fi
            _mol = _Chem.MolFromSmiles(str(_s))
            if _fi is not None and _mol is not None:
                C['elcache'][_s] = np.array([_v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in _mol.GetAtoms()][:int(_fi['n_atoms'])], dtype=np.uint8)
            else:
                C['elcache'][_s] = np.zeros(1, dtype=np.uint8)
        if _s not in C['gcache']:
            C['gcache'][_s] = _v6k.smiles_to_graph(str(_s), max_atoms=96)
        n += 1
    if n > 300:
        break
print(f'E: cache loop ok ({n} smiles, {time.time()-t0:.1f}s)', flush=True)

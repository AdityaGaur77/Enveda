import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5bench_base as B
from score_jnliang import (bench_rows, load_nets, V10D, V9D, CPD, XID, V11D, REPO)

import torch
torch.set_num_threads(6)
import numpy as np
import magma_v2_kit as _mk
import v6_phys_kit as _v6k
from rdkit import Chem as _Chem, RDLogger as _RDLogger
_RDLogger.DisableLog('rdApp.*')

bench = B.load_bench()
sc, gl, _ = B.load_signals()
lists = B.baseline_lists(bench, sc, gl)
bench_by_mid = {m['mid']: m for m in bench}

C = dict(gcache={}, fcache={}, fcache255={}, fcache256={}, fcache191={}, elcache={}, ftcache={})
C['dummy_g'] = _v6k.smiles_to_graph('C', max_atoms=96)
mid0 = bench[0]['mid']
for _s in lists[mid0]['top25']:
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
print('caches for mol0 done', flush=True)

nets = load_nets()
formula, _key = B.chem()
mid = mid0
L = lists[mid]
cands = L['top25']
rows = bench_rows(bench_by_mid[mid]['spectra'])
print('rows:', len(rows), 'cands:', len(cands), flush=True)
from score_jnliang import run_molecule
t0 = time.time()
out, tm = run_molecule(mid, cands, rows, nets, C, formula)
print('run ok in', time.time() - t0, 's | tm:', {k: round(v, 2) for k, v in tm.items()}, flush=True)
n_finite = sum(1 for v in out.values() if v and sum(x is not None and np.isfinite(x) for x in v) == 4)
print('entries with all-4 finite:', n_finite, '/', len(out), flush=True)
print('sample:', list(out.items())[:2], flush=True)

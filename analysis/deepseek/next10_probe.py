"""Inspect the MSG-free bench structure: list lengths, truth ranks, model coverage."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
print('n mols', len(mols))
print('keys', list(mols[0].keys()))
print('sc keys', list(mols[0]['sc'].keys()), {k: type(v).__name__ for k, v in mols[0]['sc'].items()})
L = [len(m['smis']) for m in mols]
print('len(smis) min/med/max', min(L), int(np.median(L)), max(L))
print('n with >=40', sum(1 for x in L if x >= 40), 'n with >=25', sum(1 for x in L if x >= 25))
print('truth rank hist (top of raw list):', np.bincount([m['truth'] for m in mols])[:12])
cov_ice = sum(1 for m in mols if any(v is not None for v in m['sc']['metfrag'].values()))
cov_gl = sum(1 for m in mols if any(v is not None for v in m['sc']['glacier'].values()))
print('ice covered mols', cov_ice, 'gl covered', cov_gl)
m = mols[0]
print('sample truth', m['truth'], 'fms0..3', m['fms'][:4])
print('ice sample', list(m['sc']['metfrag'].items())[:3])
print('gl  sample', list(m['sc']['glacier'].items())[:3])
print('flags', {k: m[k] for k in m if k not in ('smis', 'fms', 'sc')})

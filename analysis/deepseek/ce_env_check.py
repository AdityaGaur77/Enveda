import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(r'C:/Users/adity/Downloads/Enveda')
bench = json.load(open(ROOT / 'work/isobench/bench.json'))
env = [m for m in bench if m['lib'] == 'enveda-np-examples']
print('enveda molecules:', len(env))
pats = {}
instr = {}
for m in env:
    for sp in m['spectra']:
        v = [float(x) for x in (sp.get('ce_ev') or []) if np.isfinite(float(x))]
        k = tuple(sorted(set(v))) if v else ('none',)
        pats[k] = pats.get(k, 0) + 1
        instr[sp.get('instrument')] = instr.get(sp.get('instrument'), 0) + 1
multi = [m for m in env if any(len([x for x in (sp.get('ce_ev') or []) if np.isfinite(float(x))]) > 1
                               for sp in m['spectra'])]
print('with multi-CE spectra:', len(multi))
msg = pd.read_csv(ROOT / 'ext/massspecgym/MassSpecGym.tsv', sep='\t')
tr = set(msg.inchikey.str[:14][msg.fold == 'train'])
print('multi-CE leak-free:', sum(m['key'] not in tr for m in multi))
print('CE patterns:', sorted(pats.items(), key=lambda kv: -kv[1])[:6])
print('instruments:', instr)

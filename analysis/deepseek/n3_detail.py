import sys, numpy as np
sys.path.insert(0, 'analysis/deepseek')
from n3_harness import build, zlist, halves, K
from a_lists import rr, after
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
D, F = build()
Dm = {d['qk']: d for d in D}

res = []
for d in D:
    if len(d['L']) < 2 or d['base'][0] - d['base'][1] >= 0.2: continue
    z = -zlist(F[d['qk']]['hbd'])
    j = int(np.argmax(z[1:min(K + 1, len(z))])) + 1
    if z[j] - z[0] > 0:
        res.append((d, j))

for d, j in res:
    t = d['t']
    if not (t == j + 1 or t == 1): continue
    qk = d['qk']
    f = F[qk]
    print(f'\n{qk} t={t} j={j}  hbd L1={f["hbd"][0]:.0f} Lj={f["hbd"][j]:.0f}  rot={f["rot"][0]:.0f}/{f["rot"][j]:.0f} '
          f'pop={f["pop"][0]:+.2f}/{f["pop"][j]:+.2f} nn={d["nn"][0]:+.2f}/{d["nn"][j]:+.2f}')
    for k in (0, j, t - 1):
        print(f'   idx{k}: hbd={f["hbd"][k]:.0f} hba={f["hba"][k]:.0f} tpsa={f["tpsa"][k]:.0f} rot={f["rot"][k]:.0f} '
              f'rings={f["rings"][k]:.0f} aro={f["aro"][k]:.0f} mw={f["mw"][k]:.0f}')
        print('      ', d['S'][k])

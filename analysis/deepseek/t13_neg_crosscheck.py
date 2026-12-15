"""Cross-check: my t13_neg_price.analyse() vs the actual cell-41 _c2_neural('a', ...) picks."""
import sys, time
from pathlib import Path
import numpy as np

R = Path(r'C:/Users/adity/Downloads/Enveda')
sys.path.insert(0, str(R / 'analysis/deepseek'))
import n1_leakfree as n
import t13_neg_price as tp

c41 = n.load_c41()
Qs, spectra = n.load_lists(c41, 'san')
n.prepare_votes(Qs, c41)
NEG = [q for q in tp.NEG]
final = {d['qk']: d['S'] for d in Qs}
S = {f'_{m}_out': {d['qk']: d['raw'][m] for d in Qs} for m in n.MODELS}
S['_audit'] = {'status': 'applied'}
formula, key = c41['_c2_chem']()
e, st = c41['_c2_neural']('a', final, S, {}, None, formula, key, float('inf'))
cell = {x['mid']: x['rank'] for x in e}
print('cell stats', dict(st))
print('cell fires on neg-only', {q: cell[q] for q in NEG if q in cell})
mine = {}
for q in NEG:
    r, info = tp.analyse({d['qk']: d for d in Qs}[q])
    if r:
        mine[q] = r
print('mine', mine)
print('MATCH', {q: cell.get(q) for q in NEG if q in cell} == mine)

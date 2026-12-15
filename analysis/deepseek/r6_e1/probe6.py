import json, collections
import numpy as np

ROOT = r'C:\Users\adity\Downloads\Enveda'

gl = json.load(open(f'{ROOT}/work/r1bench/scores_glacier_stock_bench_mix.json'))
bench = json.load(open(f'{ROOT}/work/r1bench/bench_mix.json'))
n_with = sum(1 for m in bench if gl.get(m['mid']))
print(f'bench_mix molecules with GLACIER scores: {n_with}/{len(bench)}')

nn = json.load(open(f'{ROOT}/work/r1bench/scores_neural_best_validation_model.json'))
n_nn = sum(1 for m in bench if nn.get(m['mid']))
print(f'bench_mix molecules with neural (best_validation) scores: {n_nn}/{len(bench)}')

# spectrum condition validity in bench_mix
import math, re, statistics
src = open(f'{ROOT}/analysis/outside/r1208b_casmi26-e1-multispectrum-adjudication-541/cell_39.py', encoding='utf-8').read()
ns = {'math': math, 're': re, 'statistics': statistics}
exec(src[src.index('def _finite_number'):src.index('def e1_pool')], ns)

ok = bad = 0
group_sizes = collections.Counter()
for m in bench:
    gsz = collections.Counter()
    for s in m['spectra']:
        row = dict(ionization_mode=s['mode'], adduct=s['adduct'], collision_energy_ev=s['ce_ev'])
        c = ns['_condition'](row)
        if c is None:
            bad += 1
        else:
            ok += 1
            gsz[c] += 1
    group_sizes.update(set(gsz.values()))
print(f'bench_mix spectra: condition ok {ok}, rejected {bad}')
print('group size dist (per-molecule set):', dict(group_sizes))

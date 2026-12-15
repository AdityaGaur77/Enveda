import json, sys, collections
import pandas as pd
import numpy as np

ROOT = r'C:\Users\adity\Downloads\Enveda'

# --- 1. bench_mix structure + group multiplicity ---
sys.path.insert(0, f'{ROOT}/analysis/isobench')
import build_bench as bb
print('MAX_SPEC =', bb.MAX_SPEC, 'ADDUCTS =', bb.ADDUCTS)

bench = json.load(open(f'{ROOT}/work/r1bench/bench_mix.json'))
print('bench_mix mols:', len(bench))
m = bench[0]
print('keys:', list(m.keys()))
print('spectra[0]:', {k: (v if not isinstance(v, list) else f'list[{len(v)}]') for k, v in m['spectra'][0].items()})
print('cands[0]:', m['cands'][0])
print('instruments:', collections.Counter(tuple(sorted({s['instrument'] for s in x['spectra']})) for x in bench[:50]))

def cond_of(s):
    mode = str(s.get('mode', '')).strip().lower()
    pol = {'positive': 'positive', 'negative': 'negative'}.get(mode)
    if pol is None:
        return None
    adduct = s.get('adduct')
    if not isinstance(adduct, str):
        return None
    ce = s.get('ce_ev') or []
    if not ce:
        return None
    bins = tuple(sorted({10 * int(np.floor(float(e) / 10)) for e in ce if e >= 0}))
    if not bins:
        return None
    return (pol, adduct, bins)

n_groups = []
n_spec = []
multi = 0
for x in bench:
    gs = {cond_of(s) for s in x['spectra']}
    gs.discard(None)
    n_groups.append(len(gs))
    n_spec.append(len(x['spectra']))
    multi += len(gs) >= 2
print(f'bench_mix: molecules with >=2 (pol,adduct,CEbin) groups: {multi}/{len(bench)}')
print('group count dist:', collections.Counter(n_groups))
print('spectra per mol dist:', collections.Counter(n_spec))

# --- 2. panel ---
panel = pd.read_parquet(f'{ROOT}/ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark/panel.parquet')
print('\npanel.parquet columns:', list(panel.columns))
print(panel.head(3).to_string())

spec = pd.read_parquet(f'{ROOT}/analysis/formula_eval/cache/panel_spectra.parquet')
print('\npanel_spectra columns:', list(spec.columns))
print('rows:', len(spec))

mc = pd.read_parquet(f'{ROOT}/ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark/main_candidates.parquet')
print('\nmain_candidates columns:', list(mc.columns))
print('rows:', len(mc))

# --- 3. sanpier split vs panel keys ---
mo = pd.read_parquet(f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1/molecules.parquet')
print('\nsanpier molecules.parquet columns:', list(mo.columns))
print('split counts:', mo['split'].value_counts().to_dict() if 'split' in mo else 'n/a')

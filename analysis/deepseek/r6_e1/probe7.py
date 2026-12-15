import collections, math, re, statistics
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

ROOT = r'C:\Users\adity\Downloads\Enveda'

src = open(f'{ROOT}/analysis/outside/r1208b_casmi26-e1-multispectrum-adjudication-541/cell_39.py', encoding='utf-8').read()
ns = {'math': math, 're': re, 'statistics': statistics}
exec(src[src.index('def _finite_number'):src.index('def e1_pool')], ns)

# panel spectra WITH CE
t = pq.read_table(f'{ROOT}/data/train.parquet',
                  columns=['ingest_lib', 'inchikey14', 'adduct', 'ionization_mode', 'precursor_mz',
                           'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities', 'num_peaks'],
                  filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
print('enveda-np-examples rows:', len(t), 'molecules:', t.inchikey14.nunique())

gsize = collections.Counter()
nvalid_g = []
conds_seen = collections.Counter()
for mid, g in t.groupby('inchikey14', sort=False):
    cc = collections.Counter()
    for r in g.to_dict('records'):
        c = ns['_condition'](r)
        if c is not None:
            cc[c] += 1
            conds_seen[c[2]] += 1
    gsize.update(cc.values())
    nvalid_g.append(len(cc))
print('panel group sizes:', dict(gsize))
print('panel valid groups per molecule:', dict(sorted(collections.Counter(nvalid_g).items())))
print('molecules with >=2 groups:', sum(1 for x in nvalid_g if x >= 2), '/', len(nvalid_g))
print('CE-bin tuples:', conds_seen.most_common(6))

# candidates: nospec scenario, same-formula, resolved structures
mc = pd.read_parquet(f'{ROOT}/ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark/main_candidates.parquet')
st = pd.read_parquet(f'{ROOT}/analysis/formula_eval/cache/panel_structures.parquet')
k2s = dict(zip(st.key.astype(str), st.smiles))
nos = mc[mc.scenario == 'structure_in_pool_no_reference'].copy()
nos['candidate_key'] = nos.candidate_key.astype(str)
truth_f = nos[nos.is_truth.astype(bool)].set_index('molecule').formula.to_dict()
n_cands, n_with_rival, truth_res = [], 0, 0
for mid, g in nos.groupby('molecule'):
    tf = truth_f.get(mid)
    gg = g[g.formula == tf]
    smis = [k2s.get(k) for k in gg.candidate_key]
    n_cands.append(sum(1 for s in smis if s))
    if sum(1 for k, s in zip(gg.candidate_key, smis) if s and not (gg.loc[gg.candidate_key == k, 'is_truth'].iloc[0] if False else False)) > 0:
        pass
    # truth resolved?
    tk = gg[gg.is_truth.astype(bool)].candidate_key
    if len(tk) and k2s.get(str(tk.iloc[0])):
        truth_res += 1
    n_rival = sum(1 for k, s in zip(gg.candidate_key, smis) if s and not bool(gg[gg.candidate_key == k].is_truth.iloc[0]))
    if n_rival >= 1:
        n_with_rival += 1
print('panel nospec: same-formula resolved cands per molecule: mean', np.mean(n_cands).round(1),
      'median', np.median(n_cands))
print('molecules with >=1 resolved same-formula rival:', n_with_rival, '/', nos.molecule.nunique())
print('truth structure resolved:', truth_res, '/', nos.molecule.nunique())

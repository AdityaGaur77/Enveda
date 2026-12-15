# check: deep_cell_coco2._dp_v10 (best_validation seed only) == np_score.py V10 on 3 held-out NP queries
import pickle, sys
import numpy as np, pandas as pd
R = 'C:/Users/adity/Downloads/Enveda'; sys.path.insert(0, R + '/research/web1208')
import deep_cell_coco2 as dc
roots = [R + '/ext/jnliang__casmi26-scorer-v7-crossphys', R + '/ext/jnliang__casmi26-scorer-v7-xinst',
         R + '/ext/jnliang__casmi26-scorer-v11-isomercross', R + '/ext/jnliang__casmi26-scorer-v10-fwdfrag',
         R + '/ext/ahmedberatozer__casmi26-v2-pool']
p = {k: str(v) for k, v in dc._dp_paths(roots).items() if v is not None}
p.pop('v10fn', None)
dc._dp_init(p, 4)
S = pickle.load(open(R + '/analysis/deepseek/work/web1208_np_scores.pkl', 'rb'))['rows']
sp = pd.read_parquet(R + '/analysis/deepseek/work/web1208_np_spectra.parquet')
print(sp.columns.tolist())
for x in S[:3]:
    g = sp[sp.key == x['qk']].head(4)
    rows = [dict(precursor_mz=r.precursor_mz, mzs=r.mzs, its=r.its, adduct=r.adduct, pol=r.pol, collision_energy_ev=r.collision_energy_ev) for r in g.itertuples()]
    v = np.array(dc._dp_v10(list(x['smiles'])[:30], rows)); o = np.array(x['v10'])[:30]
    print(x['qk'], len(rows), 'corr %.4f maxabs %.4g' % (np.corrcoef(v, o)[0, 1], np.nanmax(np.abs(v - o))))

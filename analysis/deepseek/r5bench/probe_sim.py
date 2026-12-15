import os
import pandas as pd

R = r'C:\Users\adity\Downloads\Enveda'
rk = pd.concat([pd.read_parquet(os.path.join(R, 'work', f'out_v69-fair{k}', 'rank_rows.parquet')).assign(shard=k) for k in (0, 1, 2)])
for k in (0, 1, 2):
    sim = pd.read_parquet(os.path.join(R, 'work', 'msgpt', f'sim{k}_test.parquet'))
    jm = set(rk.loc[rk.shard == k, 'mid'].astype(str))
    sm = set(sim.molecule_id.astype(str))
    print(f'shard{k}: sim rows {len(sim)} mids {len(sm)} | judge mids {len(jm)} | judge in sim {len(jm & sm)}')
    if k == 0:
        print('sim cols:', list(sim.columns))
        print(sim[['molecule_id', 'adduct', 'ionization_mode', 'precursor_mz']].head(3).to_string())
        print('ce sample:', sim.collision_energy_ev.head(3).tolist())
# rank_rows candidate smiles vs sim spectra availability per mol
print('rank_rows smiles format sample:', rk.smiles.iloc[0])

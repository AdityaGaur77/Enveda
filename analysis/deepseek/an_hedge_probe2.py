import pandas as pd
for p in ['analysis/deepseek/work/analog_var_neighbors_2ad.parquet',
          'analysis/deepseek/work/an_cold_enveda_neighbors.parquet',
          'analysis/deepseek/work/an_slots_nb_warm.parquet']:
    df = pd.read_parquet(p)
    print(p, df.shape, list(df.columns))
    print(df.head(3).to_string())
    print()
# rank_rows / sim_truth
rk = pd.read_parquet('work/out_v66-sim0/rank_rows.parquet')
print('rank_rows', rk.shape, list(rk.columns))
print(rk.head(3).to_string())
st = pd.read_csv('work/out_v66-sim0/sim_truth.csv')
print('sim_truth', st.shape, list(st.columns))
print(st.head(3).to_string())

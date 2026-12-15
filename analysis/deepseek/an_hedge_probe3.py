import pandas as pd
nb = pd.read_parquet('analysis/deepseek/work/an_slots_nb_warm.parquet')
print('rows', len(nb), 'keys', nb.key.nunique())
print('prank counts', nb.prank.value_counts().sort_index().to_dict())
pop = pd.read_parquet('analysis/deepseek/work/big_depth_population.parquet')
print('pop', pop.shape, list(pop.columns))
print(pop.head(2).to_string())

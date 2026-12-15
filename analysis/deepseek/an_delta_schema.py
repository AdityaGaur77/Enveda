import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
pop = pd.read_parquet(W / "big_depth_population.parquet")
print("population", pop.shape)
print(pop.dtypes)
print(pop.head(3).to_string()[:1500])
nb = pd.read_parquet(W / "analog_var_neighbors_2ad.parquet")
print("\nneighbors", nb.shape, list(nb.columns))
print(nb.head(4).to_string()[:1200])
print("\ndelta describe")
print(nb.delta.describe())

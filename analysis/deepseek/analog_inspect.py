import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
pop = pd.read_parquet(W / "big_depth_population.parquet")
nb = pd.read_parquet(W / "analog_neighbors_smoke.parquet")
print("pop head")
print(pop.head(5).to_string())
print("\nneighbors")
print(nb[["key", "prank", "libkey", "modcos", "nmatch", "delta", "qadduct", "libadduct", "smiles"]].head(12).to_string())

import pandas as pd
from pathlib import Path
R = Path(r"C:/Users/adity/Downloads/Enveda")
p = R/"ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
print([x.name for x in p.iterdir()])
d = pd.read_csv(p/"pool_popularity.csv")
print(d.shape, list(d.columns))
print(d.head(4).to_string())

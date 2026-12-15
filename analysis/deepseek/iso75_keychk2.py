import pandas as pd
from pathlib import Path
R=Path(r"C:/Users/adity/Downloads/Enveda")
p=pd.read_csv(R/"ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/pool_popularity.csv",usecols=["inchikey14","smiles","formula","pop"])
for k in ("OGWKCGZFUXNPDA","BJNVHGBUZNDLFU","YVLIOQXIRLMSNG","GRBXNADBNJGZRK","HWSDLRGLVXYFFH","BUATUUXFKHDWBY","YAMQPMSSNAUEDN"):
    q=p[p.inchikey14==k]
    print(k, "rows", len(q))
    if len(q): print("   ", q.iloc[0].smiles, q.iloc[0].formula, q.iloc[0]["pop"])

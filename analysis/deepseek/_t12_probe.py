import numpy as np, pandas as pd, pickle
from pathlib import Path
R = Path(r"C:/Users/adity/Downloads/Enveda")
W = R / "analysis/deepseek/work"
import sys
sys.path.insert(0, str(R / "analysis/deepseek"))
import n1_leakfree as n

c41 = n.load_c41()
Q, spectra = n.load_lists(c41, "nnpop")
print("n lists", len(Q))
d = Q[0]
print("keys of a row:", sorted(d.keys()))
print("qk", d["qk"], "n_pool", d["n_pool"], "t", d["t"], "weak", d["weak"], "has_mh", d["has_mh"])
print("S[:5]", d["S"][:5])
print("keys[:5]", d["keys"][:5])
print("raw models", list(d["raw"].keys()))
for m, v in d["raw"].items():
    print(m, "n=", len(v), "sample", list(v.items())[:2])
print("formula[:5]", d["formula"][:5])
print("metric[:5]", d["metric"][:5])

# pop distribution
pops = []
for d in Q:
    pass
# look at one scores row
rows = pd.read_pickle(W / "r5_scores_1000.pkl")["rows"]
print("score row fields:", sorted(rows[0].keys()))
print("san sample", rows[0]["san"][:5] if "san" in rows[0] else "no san")
print("LAM", n.LAM, "MODELS", n.MODELS, "DRAWS", n.DRAWS, "SEED", n.SEED)

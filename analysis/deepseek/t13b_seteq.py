import json
import pickle
from pathlib import Path

import pandas as pd

W = Path(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work")
clean = set(pd.read_parquet(W / "r5_clean150.parquet").key.astype(str))
ICE = json.loads((W / "brsig_ice_out.json").read_text(encoding="utf8"))
GL = json.loads((W / "brsig_gl_out.json").read_text(encoding="utf8"))
INP = {str(m["mid"]): [str(c) for c in m["cands"]]
       for m in json.loads((W / "brsig_ice_in_r5.json").read_text(encoding="utf8"))}
zero = {q for q in INP if not any(ICE.get(q, {}).get(s) is not None or GL.get(q, {}).get(s) is not None
                                  for s in INP[q])}
print("molecules sent", len(INP), "zero-scored", len(zero), "zero-scored & clean", len(zero & clean))
print("zero-scored outside clean:", sorted(zero - clean))
Q = pickle.load(open(W / "t13b_Q_nnpop.pkl", "rb"))
mh = {d["qk"] for d in Q if not d["has_mh"]}
print("clean no-[M+H]+", len(mh))
print("equal to zero-scored & clean:", mh == (zero & clean))
print("diff:", sorted(mh ^ (zero & clean)))

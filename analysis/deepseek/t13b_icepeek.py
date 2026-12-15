import json
import pickle
from pathlib import Path

import pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
W = R / "analysis/deepseek/work"

for name in ("brsig_ice_out.json", "brsig_ice_out2.json", "brsig_ice_in_r5.json", "brsig_gl_out.json"):
    p = W / name
    try:
        d = json.loads(p.read_text(encoding="utf8"))
        print("==", name, type(d).__name__, (list(d.keys())[:12] if isinstance(d, dict) else len(d)))
        if isinstance(d, dict):
            k0 = list(d.keys())[0]
            v = d[k0]
            print("   first", k0, "->", type(v).__name__, (list(v)[:6] if isinstance(v, (dict, list)) else str(v)[:120]))
            if isinstance(v, dict):
                k1 = list(v.keys())[0]
                print("   second", k1, "->", str(v[k1])[:160])
        else:
            print("   first", str(d[0])[:200])
    except Exception as e:
        print("==", name, "ERR", repr(e)[:200])

for name in ("brsig_feats_ice.pkl", "brsig_specmeta_r5.pkl"):
    try:
        x = pickle.load(open(W / name, "rb"))
        print("==", name, type(x).__name__, (list(x.keys())[:10] if isinstance(x, dict) else len(x)))
        if isinstance(x, dict):
            k0 = list(x.keys())[0]
            print("   first", k0, "->", type(x[k0]).__name__, str(x[k0])[:200])
        elif isinstance(x, pd.DataFrame):
            print(x.head(3).to_string()[:600])
    except Exception as e:
        print("==", name, "ERR", repr(e)[:300])

import pickle
from pathlib import Path
import pandas as pd
W = Path(__file__).resolve().parents[0] / "work"
F = pickle.load(open(W / "brsig_feats_ice.pkl", "rb"))
clean = set(pd.read_parquet(W / "r5_clean150.parquet").key.astype(str))
print("dict", len(F), "clean entries", len(set(F) & clean))
print("nonempty clean", sum(any(v.get("ice") is not None for v in F.get(k, {}).values()) for k in clean))
for k in sorted(clean)[:1]:
    print("sample", k, len(F.get(k, {})), list(F.get(k, {}).items())[:1])
for name in ("brsig_ice_out.json", "brsig_ice_out2.json", "brsig_gl_out.json"):
    import json
    d = json.load(open(W / name))
    print(name, "entries", len(d), "clean", len(set(d) & clean),
          "nonempty clean", sum(bool(d.get(k)) for k in clean))

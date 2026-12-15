import json
import os

import pandas as pd

OUT = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\out_class3"
for f in sorted(os.listdir(OUT)):
    print("FILE", f, os.path.getsize(os.path.join(OUT, f)))

p = os.path.join(OUT, "channel_panel.json")
if os.path.exists(p):
    d = json.load(open(p, encoding="utf-8"))
    print("channel_panel type", type(d), len(d))
    rec = d[0] if isinstance(d, list) else d
    if isinstance(rec, dict):
        print("keys", list(rec)[:40])
        for k, v in rec.items():
            print("  ", k, repr(v)[:160])
    else:
        print(repr(d)[:1500])

for f in ("panel_hidden_population.csv", "reach_audit.csv"):
    q = os.path.join(OUT, f)
    if os.path.exists(q):
        df = pd.read_csv(q)
        print("\n==", f, df.shape)
        print(df.columns.tolist())
        if "n_window" in df.columns:
            print(df.n_window.describe().round(1).to_dict())
        print(df.head(3).to_string()[:1200])

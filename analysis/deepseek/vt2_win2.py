import json
import os

import numpy as np

OUT = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\out_class3"
d = json.load(open(os.path.join(OUT, "channel_panel.json"), encoding="utf-8"))
nw = np.array([r["n_window"] for r in d], float)
npv = np.array([r["npar_vt"] for r in d], float)
print("channel_panel n=%d" % len(d))
print("n_window sorted:", sorted(int(x) for x in nw))
print("n_window median %.0f mean %.0f min %.0f max %.0f" % (np.median(nw), nw.mean(), nw.min(), nw.max()))
print("npar_vt: ", sorted(int(x) for x in npv))
print("would_rank1", sum(1 for r in d if r["would_rank1"]), "fill_rank<=8",
      sum(1 for r in d if r.get("fill_rank") and r["fill_rank"] <= 8))
for n in (500, 1000, 1500, 2000, 2500, 3000, 4000):
    print(f"  share with n_window < {n}: {float((nw < n).mean()):.2%}")

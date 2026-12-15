import json
import os

import numpy as np
import pandas as pd

ROOT = r"C:\Users\adity\Downloads\Enveda"

df = pd.read_csv(os.path.join(ROOT, r"analysis\deepseek\out_class3\reach_audit.csv"))
print("rows:", len(df), "cols:", list(df.columns))
df["cls3ish"] = df.lib != "enveda-np-examples"

for pop, sel in [("all1475", df.index == df.index),
                 ("popNaN88", None),
                 ("enveda130", df.lib == "enveda-np-examples")]:
    if sel is None:
        # approximate the 88: pop-NaN flag was not saved; recompute from bench
        b = json.load(open(os.path.join(ROOT, r"work\isobench\bench.json"), encoding="utf-8"))
        popnan = {m["mid"]: not np.isfinite(next((c["pop"] for c in m["cands"] if c["truth"]), float("nan"))) for m in b}
        sel = df.mid.map(popnan).fillna(False).astype(bool)
    d = df[sel]
    print(f"{pop}: n={len(d)} reach_vt={float((d.npar_vt>0).mean()):.3f} "
          f"reach_vt_new={float((d.npar_vt_new>0).mean()):.3f} "
          f"npar_median={float(d[d.npar_vt>0].npar_vt.median()) if (d.npar_vt>0).any() else 0:.1f}")

# the 88: distribution of npar among VT-missed
b = json.load(open(os.path.join(ROOT, r"work\isobench\bench.json"), encoding="utf-8"))
popnan = {m["mid"]: not np.isfinite(next((c["pop"] for c in m["cands"] if c["truth"]), float("nan"))) for m in b}
d88 = df[df.mid.map(popnan).fillna(False).astype(bool)]
print("\n88 pop-NaN: npar_vt==0:", int((d88.npar_vt == 0).sum()), "| npar_new==0:", int((d88.npar_vt_new == 0).sum()))
print(d88[d88.npar_vt_new == 0][["mid", "lib"]].to_string())

en = df[df.lib == "enveda-np-examples"]
print("\nenveda-130 VT-missed (npar_new==0):", int((en.npar_vt_new == 0).sum()))
print(en[en.npar_vt_new == 0][["mid"]].head(20).to_string())

# validation rate
vr = df[df.val_n > 0]
print("\nforward validation:", int(vr.val_ok.sum()), "/", int(vr.val_n.sum()),
      "=", round(float(vr.val_ok.sum() / max(vr.val_n.sum(), 1)), 3))

# panel benchmark files
pb = os.path.join(ROOT, r"ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark")
panel = pd.read_parquet(os.path.join(pb, "panel.parquet"))
print("\npanel.parquet:", panel.shape, list(panel.columns))
print(panel.head(3).to_string())
mc = pd.read_parquet(os.path.join(pb, "main_candidates.parquet"))
print("\nmain_candidates:", mc.shape, list(mc.columns))
print(mc.head(3).to_string())
rj = json.load(open(os.path.join(pb, "results_main_channel.json")))
print("\nresults_main_channel keys:", list(rj)[:10])
print(json.dumps(rj, indent=1)[:800])

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = r"C:\Users\adity\Downloads\Enveda"
sys.path.insert(0, os.path.join(ROOT, "analysis", "deepseek"))
import vt_lib as L  # noqa: E402

tsv = os.path.join(ROOT, "ext", "massspecgym", "MassSpecGym.tsv")
df = pd.read_csv(tsv, sep="\t", usecols=["inchikey", "fold"], low_memory=False)
df["ik14"] = df.inchikey.astype(str).str[:14]
msg_all = set(df.ik14) - {"nan"}
msg_train = set(df.ik14[df.fold == "train"]) - {"nan"}

pm = L.load_pool()
src = pm.src.values
keys = pm.key.values
in_all = np.array([k in msg_all for k in keys])
in_tr = np.array([k in msg_train for k in keys])
for s in sorted(set(src)):
    m = src == s
    print(f"pool src={s}: n={m.sum():>7} | in MSG all {in_all[m].mean():.3f} | in MSG train {in_tr[m].mean():.3f}")

res = json.load(open(os.path.join(ROOT, r"analysis\deepseek\out_class3\glsim_rank.json"), encoding="utf-8"))

def stats(rows, tag):
    if not rows:
        print(f"{tag}: empty")
        return
    cr = [r["cos_rank"] for r in rows]
    fr = [r["fused_rank"] for r in rows]
    ch = [r["channel_rank"] if r["channel_rank"] else 99 for r in rows]
    print(f"{tag}: n={len(rows)} | cos<=3 {sum(x <= 3 for x in cr)}/{len(cr)} med {np.median(cr):.0f} | "
          f"fused<=3 {sum(x <= 3 for x in fr)}/{len(fr)} med {np.median(fr):.0f} | channel med {np.median(ch):.0f}")

leak_tr, leak_ot, clean = [], [], []
for r in res:
    ik = L.ik14_plain(r["truth"])
    if ik in msg_train:
        leak_tr.append(r)
    elif ik in msg_all:
        leak_ot.append(r)
    else:
        clean.append(r)
stats(leak_tr, "MSG-train truths")
stats(clean, "LEAK-FREE truths")
json.dump(dict(n=len(res), leak_train=len(leak_tr), leak_other=len(res) - len(leak_tr) - len(clean),
               clean=len(clean), clean_rows=clean),
          open(os.path.join(ROOT, r"analysis\deepseek\out_class3\glsim_leakcheck.json"), "w"), indent=1)
print("\nleak-free truths:")
for r in clean:
    print(f"  {r['molecule']} ch={r['channel_rank']} cos={r['cos']:.3f} cos_rank={r['cos_rank']} fused={r['fused_rank']}")

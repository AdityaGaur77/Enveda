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
print(f"MSG tsv rows {len(df)} | unique ik14 all {len(msg_all)} | train-fold {len(msg_train)}")
print("fold values:", df.fold.value_counts().to_dict())

res = json.load(open(os.path.join(ROOT, r"analysis\deepseek\out_class3\glsim_rank.json"), encoding="utf-8"))
leak_train, leak_other, clean = [], [], []
for r in res:
    ik = L.ik14_plain(r["truth"])
    if ik in msg_train:
        leak_train.append(r)
    elif ik in msg_all:
        leak_other.append(r)
    else:
        clean.append(r)
print(f"\nglsim truths {len(res)} | MSG train-fold (GLACIER-trained): {len(leak_train)} | "
      f"MSG other fold: {len(leak_other)} | leak-free: {len(clean)}")

def stats(rows, tag):
    if not rows:
        print(f"{tag}: empty")
        return
    cr = [r["cos_rank"] for r in rows]
    fr = [r["fused_rank"] for r in rows]
    ch = [r["channel_rank"] for r in rows]
    print(f"{tag}: n={len(rows)} | cos_rank<=3 {sum(x <= 3 for x in cr)}/{len(cr)} median {np.median(cr):.0f} | "
          f"fused<=3 {sum(x <= 3 for x in fr)}/{len(fr)} median {np.median(fr):.0f} | channel median {np.median(ch):.0f}")

stats(leak_train, "MSG-train (leaky)")
stats(leak_other, "MSG-other-fold")
stats(clean, "LEAK-FREE")
json.dump(dict(n=len(res), leak_train=len(leak_train), leak_other=len(leak_other), clean=len(clean),
               clean_rows=clean),
          open(os.path.join(ROOT, r"analysis\deepseek\out_class3\glsim_leakcheck.json"), "w"), indent=1)
print("\nleaky truth keys:", [L.ik14_plain(r['truth']) for r in leak_train + leak_other])

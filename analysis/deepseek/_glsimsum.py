import json
import os

import numpy as np

p = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\out_class3\glsim_rank.json"
if not os.path.exists(p):
    print("no glsim_rank.json")
    raise SystemExit
res = json.load(open(p, encoding="utf-8"))
print("molecules:", len(res))
for r in res:
    print(f"{r['molecule']} ch={r['channel_rank']} cos={r['cos']:.3f} "
          f"cos_rank={r['cos_rank']} fused={r['fused_rank']} top_rivals={r['top_rivals']}")
cr = [r["cos_rank"] for r in res]
fr = [r["fused_rank"] for r in res]
print(f"\ncos_rank<=2: {sum(x <= 2 for x in cr)}/{len(cr)} median {np.median(cr)}")
print(f"fused_rank<=3: {sum(x <= 3 for x in fr)}/{len(fr)} median {np.median(fr)}")

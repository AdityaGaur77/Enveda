from pathlib import Path
import json
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
df = pd.DataFrame(json.loads((ROOT / "analysis/deepseek/work/big_depth_bench.json").read_text())["rows"])
for col in ["rank_pop", "rank_model", "rank_blend"]:
    r = df[col].astype(float)
    print(col, {f"top{k}": float((r <= k).mean()) for k in [1, 5, 10, 25, 60, 200]},
          "mrr5", float((1 / r.where(r <= 5)).fillna(0).mean()))
    print("  top5 ranks", r[r <= 5].astype(int).tolist())
    # optimistic direct-rank MRR if each PubChem top-5 is inserted at output slot 2,4,6,8,10
    m = sum(1 / (2 * int(x)) for x in r[r <= 5])
    print("  merge_slot_mrr", m / len(r), "gain", 0.4 * (796 / 897) * m / len(r))

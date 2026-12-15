import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
d = json.loads((ROOT / "analysis/deepseek/work/big_depth_bench.json").read_text())
print("wall_secs", d["wall_secs"], "workers", d["workers"], "n", d["n_tasks"])
print(json.dumps(d["metrics"], indent=1)[:2500])

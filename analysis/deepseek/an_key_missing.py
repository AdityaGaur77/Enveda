import re
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
pop = pd.read_parquet(W / "big_depth_population.parquet")
log = (W / "an_key_evidence.log").read_text(encoding="utf-8", errors="ignore")
done = re.findall(r"^done (\S+)", log, re.M)
keys = [str(k) for k in pop.key]
print("population", len(keys), "done", len(done))
print("missing", [k for k in keys if k not in set(done)])
print("dupes done", len(done) - len(set(done)))

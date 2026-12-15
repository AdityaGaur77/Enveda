import pandas as pd, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
hits = []
for p in ROOT.rglob("*.csv"):
    s = str(p).lower()
    if any(k in s for k in ("submission", "sub_stage", "sample")):
        hits.append(p)
for p in hits[:60]:
    try:
        df = pd.read_csv(p, dtype=str, nrows=5)
        n = sum(1 for _ in open(p, encoding="utf-8")) - 1
        print(f"{n:5d} {list(df.columns)[:3]} {str(p)[len(str(ROOT))+1:][:90]}")
    except Exception as e:
        print("ERR", p.name, e)

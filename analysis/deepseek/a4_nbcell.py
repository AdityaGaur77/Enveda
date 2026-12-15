import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
NB = r"C:\Users\adity\Downloads\Enveda\kaggle\p524\casmi26-p524.ipynb"
nb = json.load(open(NB, encoding="utf-8"))
import sys as _s
for idx in [int(x) for x in _s.argv[1:]]:
    c = nb["cells"][idx]
    src = "".join(c["source"])
    print(f"================ cell {idx} ({c['cell_type']}) len={len(src)} ================")
    print(src[:6000])
    if len(src) > 6000:
        print(f"... [truncated, {len(src)-6000} more chars]")
    print()

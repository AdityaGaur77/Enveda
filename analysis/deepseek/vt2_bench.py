import json, sys
from pathlib import Path
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
b = json.loads((ROOT / "work/isobench/bench.json").read_text(encoding="utf-8"))
print(type(b), len(b))
m = b[0]
print("keys", list(m.keys()))
for k, v in m.items():
    if k == "cands":
        print("cands", type(v), len(v), list(v[0].keys()))
        continue
    if k == "spectra":
        print("spectra", type(v), len(v), list(v[0].keys()))
        print("  s0", {kk: (vv[:3] if isinstance(vv, list) else vv) for kk, vv in v[0].items()})
        continue
    print(k, repr(v)[:200])

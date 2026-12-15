import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
d = json.loads((ROOT / "work/isobench/scores_glacier_all.json").read_text())
print("keys:", list(d))
for k in d:
    v = d[k]
    inner = next(iter(v.values()))
    print(k, "mols", len(v), "sample", list(inner.items())[:2])
log = (ROOT / "work/isobench/glacier_all.log").read_text(encoding="utf-8", errors="replace").splitlines()
print("glacier_all.log lines", len(log))
for ln in log[:6] + log[-6:]:
    print("  |", ln[:300])
log2 = (ROOT / "work/isobench/glacier.log").read_text(encoding="utf-8", errors="replace").splitlines()
print("glacier.log lines", len(log2))
for ln in log2[:4] + log2[-4:]:
    print("  |", ln[:300])

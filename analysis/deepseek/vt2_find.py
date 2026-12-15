import json, re, sys
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")

def cells_of(path):
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for i, c in enumerate(nb.get("cells", [])):
        src = "".join(c.get("source", []))
        out.append((i, c.get("cell_type"), src))
    return out

targets = [
    ROOT / "kaggle/a511-nist/casmi26-a511-nist.ipynb",
    ROOT / "kaggle/p500/casmi26-p500.ipynb",
    ROOT / "kaggle/p500/casmi26-p500-vt2.ipynb",
]
pat = re.compile(r"VT_RULE|vt_lists|matching_transforms|max_steps|def derive|_VT_FILES|vt_core")
for p in targets:
    if not p.exists():
        print("MISSING", p)
        continue
    print("=" * 70)
    print(p)
    for i, ct, src in cells_of(p):
        hits = sorted(set(pat.findall(src)))
        if hits:
            print(f"  cell {i} [{ct}] hits={hits} len={len(src)}")

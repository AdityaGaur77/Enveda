"""Find the actual identity-dedup code in the p524 notebook and in the shipped casmi package."""
import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
nb = json.loads((ROOT / "kaggle/p524/casmi26-p524.ipynb").read_text(encoding="utf-8"))
pat = re.compile(r"(drop_duplicates|duplicat|identical|seen|unique|distinct)", re.I)
for i, c in enumerate(nb["cells"]):
    if c.get("cell_type") != "code":
        continue
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    lines = src.splitlines()
    hits = [(j, ln) for j, ln in enumerate(lines) if pat.search(ln)]
    if hits and any(len(ln) < 200 for _, ln in hits):
        print(f"\n===== cell {i} ({len(lines)} lines)")
        for j, ln in hits:
            if len(ln) > 200:
                continue
            print(f"{j+1}: {ln.strip()[:180]}")

print("\n\n=== score_key / metric key definitions in repo ===")
for p in sorted(ROOT.glob("ext/**/casmi/chem.py")):
    txt = p.read_text(encoding="utf-8", errors="ignore")
    if "score_key" in txt:
        print("\n--", p.relative_to(ROOT))
        m = re.search(r"def score_key.*?(?=\ndef |\Z)", txt, re.S)
        print(m.group(0)[:1800] if m else "no def")

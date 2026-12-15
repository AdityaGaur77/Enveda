import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
w = ROOT / "analysis/deepseek/p514/work"
a = (w / "casmi26-exp365-parent512-icegl065-r1lock" / "c30.py").read_text(encoding="utf-8")
b = (w / "casmi26-exp369-0514-nlcr1-gl065" / "c24.py").read_text(encoding="utf-8")
c = (w / "casmi26-exp367-0514-top40-lam06" / "c24.py").read_text(encoding="utf-8")
print("exp365 c30 == exp369 c24:", a == b, "| lens", len(a), len(b))
print("exp367 c24 == exp369 c24:", c == b, "| len", len(c))
if a != b:
    la, lb = a.splitlines(), b.splitlines()
    for i, (x, y) in enumerate(zip(la, lb)):
        if x != y:
            print(f"  line {i+1}: 365: {x[:100]!r}")
            print(f"  line {i+1}: 369: {y[:100]!r}")
    print("  len lines", len(la), len(lb))

# kz cells: find E180X / VT / fusion cells and the anchor count
nb = json.loads((ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb").read_text(encoding="utf-8"))
code = ["".join(c.get("source", "")) for c in nb["cells"] if c.get("cell_type") == "code"]
whole = "\n@@\n".join(code)
for tag in ["E180X", "VIRTUAL NATURAL-PRODUCT TIER", "Forward MS/MS Isomer Fusion", "nlc"]:
    hits = [i for i, s in enumerate(code) if tag.lower() in s.lower()]
    print(tag, "->", hits, f"({whole.count(tag)} occurrences in code-cell text)")
anchor = "# ===== VIRTUAL NATURAL-PRODUCT TIER (casmi26-vt0) ====="
print("anchor count in whole notebook:", whole.count(anchor))
for i, s in enumerate(code):
    if anchor in s:
        print(f"VT cell index {i}: first lines:")
        print("\n".join(s.splitlines()[:3]))

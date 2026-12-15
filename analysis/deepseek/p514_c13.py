"""Is kz's 109k inline cell ('v8 mass rank-1 rule + learned isomer reranker') present in our a511-nist at all?"""
import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OURS = ROOT / "kaggle/a511-nist/casmi26-a511-nist.ipynb"
KZ = ROOT / "ref_notebooks/p514/casmi26-0-514-exp355-ice-gl-guarded-h1n1/casmi26-0-514-exp355-ice-gl-guarded-h1n1.ipynb"
X365 = ROOT / "ref_notebooks/p514/casmi26-exp365-parent512-icegl065-r1lock/casmi26-exp365-parent512-icegl065-r1lock.ipynb"


def cells(p):
    nb = json.loads(Path(p).read_text(encoding="utf-8"))
    return ["".join(c.get("source", "")) for c in nb["cells"] if c.get("cell_type") == "code"]


o = cells(OURS)
k = cells(KZ)
x = cells(X365)
otext = "\n".join(o)
xtext = "\n".join(x)

big = k[13]
lines = [ln.strip() for ln in big.splitlines() if len(ln.strip()) > 25]
miss_o = [ln for ln in lines if ln not in otext]
miss_x = [ln for ln in lines if ln not in xtext]
print(f"kz c13: {len(big)} chars, {len(lines)} substantial lines")
print(f"  lines NOT found verbatim in ours   : {len(miss_o)} ({len(miss_o) / len(lines):.0%})")
print(f"  lines NOT found verbatim in exp365 : {len(miss_x)} ({len(miss_x) / len(lines):.0%})")
print("  first 8 lines missing from ours:")
for ln in miss_o[:8]:
    print("   |", ln[:150])
# what identifiers does kz c13 define that ours never mentions?
names = sorted(set(re.findall(r"^\s*(?:def|class)\s+(\w+)", big, re.M)) |
               set(re.findall(r"^\s*([A-Za-z_]\w*)\s*=\s*(?:\{|\[|dict\(|np\.|pd\.)", big, re.M)))
print(f"kz c13 defines {len(names)} names; missing from ours:",
      [n for n in names if not re.search(r"\b" + re.escape(n) + r"\b", otext)][:25])

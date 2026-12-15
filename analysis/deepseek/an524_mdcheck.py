import sys, re
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
p = Path(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/an_stack524.md")
lines = p.read_text(encoding="utf-8").splitlines()
print("lines:", len(lines), "| line1:", lines[0])
bad = 0
for i, ln in enumerate(lines, 1):
    if ln.startswith("|"):
        n = ln.count("|") - 1
        # table rows should have consistent counts within their block; just report odd counts vs neighbours
        if n < 2:
            print(f"  suspicious table row {i}: pipes={n} :: {ln[:100]}")
            bad += 1
# report the pipe counts of consecutive table blocks
blocks, cur = [], []
for i, ln in enumerate(lines, 1):
    if ln.startswith("|"):
        cur.append((i, ln.count("|") - 1))
    else:
        if cur:
            blocks.append(cur); cur = []
if cur:
    blocks.append(cur)
for b in blocks:
    counts = sorted({c for _, c in b})
    print(f"table at line {b[0][0]}-{b[-1][0]}: rows={len(b)} cell-counts={counts}")
    if len(counts) != 1:
        for i, c in b:
            print("   ", i, c, lines[i-1][:110])
print("PENDING present:", "PENDING" in lines[0])

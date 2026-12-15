import re
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")


def tables(p):
    txt = p.read_text(encoding="utf-8", errors="replace")
    out = {}
    for m in re.finditer(r"^  ([a-zA-Z0-9_.]+)\s+top1 ([\d.]+) top5 ([\d.]+) med\s+([\d.]+) mrr5 ([\d.]+) gain ([+\-][\d.]+)\s+resc\s+(\d+) brk\s+(\d+)$",
                         txt, re.M):
        out.setdefault(m.group(1), []).append(
            (m.group(2), m.group(3), m.group(4), m.group(5), m.group(7), m.group(8)))
    return out


a = tables(W / "analog_variants_2ad.txt")
b = tables(W / "analog_variants_3ad.txt")
print("arms 2ad", len(a), "3ad", len(b))
same, diff = [], []
for k in sorted(set(a) & set(b)):
    if a[k] == b[k]:
        same.append(k)
    else:
        diff.append((k, a[k], b[k]))
print("identical arms", len(same))
for k in same:
    print("   ", k)
print("differing arms", len(diff))
for k, x, y in diff:
    print("   ", k, "\n      2ad", x, "\n      3ad", y)

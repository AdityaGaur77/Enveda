import re
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\HANDOFF.md")
txt = p.read_text(encoding="utf-8", errors="replace")
pats = ["rr8full"]
seen = set()
out = []
for m in re.finditer("|".join(pats), txt):
    s = max(0, m.start() - 100)
    e = min(len(txt), m.end() + 160)
    key = txt[s:e][:60]
    if key in seen:
        continue
    seen.add(key)
    line_no = txt.count("\n", 0, m.start()) + 1
    out.append(f"L{line_no}: {' '.join(txt[s:e].split())[:250]}")
Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\tierens_rr8_grep.txt").write_text(
    "\n\n".join(out), encoding="utf-8")
print(f"{len(out)} snippets")

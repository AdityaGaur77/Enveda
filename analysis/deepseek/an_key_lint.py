from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\an_key.md")
lines = p.read_text(encoding="utf-8").splitlines()
print("lines", len(lines), "| first:", lines[0])
bad = []
for i, line in enumerate(lines, 1):
    if line.startswith("|"):
        cells = line.count("|") - 1
        bad.append((i, cells))
print("table rows (line, cells):", bad)
print("PENDING present:", any("PENDING" in x for x in lines))
print("words", sum(len(x.split()) for x in lines))

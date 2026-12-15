"""Word count of the report body (excluding tables? no - including, as the brief means prose)."""
import re
import sys
from pathlib import Path

p = Path(sys.argv[1] if len(sys.argv) > 1 else
         Path(__file__).resolve().parent.parent / "r5_train.md")
txt = p.read_text(encoding="utf-8")

# strip markdown table rows and the pipe separators, count remaining words + cells
words = 0
cells = 0
for line in txt.splitlines():
    s = line.strip()
    if s.startswith("|"):
        cells += len([c for c in s.strip("|").split("|") if c.strip()])
        continue
    s = re.sub(r"[`*_#>]", "", s)
    words += len(s.split())
print(f"prose_words={words} table_cells={cells} total={words + cells}")

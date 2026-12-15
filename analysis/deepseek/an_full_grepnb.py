"""Grep a notebook's concatenated source for patterns with context."""
import json
import re
import sys
from pathlib import Path

nb = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
src = "\n".join("".join(c["source"]) for c in nb["cells"])
for pat in sys.argv[2:]:
    print("==", pat)
    hits = list(re.finditer(pat, src))
    print("   hits:", len(hits))
    for m in hits[:4]:
        a, b = max(0, m.start() - 120), min(len(src), m.end() + 160)
        print("   ..." + src[a:b].replace("\\n", " ").replace("\n", " | "))

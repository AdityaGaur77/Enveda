import json
import sys
from pathlib import Path

p = Path(sys.argv[1])
nb = json.loads(p.read_text(encoding="utf-8"))
src = "".join("".join(c.get("source", [])) for c in nb["cells"])
print("chars", len(src))
for i, line in enumerate(src.splitlines()):
    low = line.lower()
    if ("_nnet" in low or "network_scores" in low or "library_raw" in low
            or "merge" in low or "slot" in low or "engine" in low):
        print(i, line[:200])

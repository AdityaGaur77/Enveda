import json
import sys
from pathlib import Path

nb = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
src = "".join("".join(c.get("source", [])) for c in nb["cells"])
lines = src.splitlines()
a, b = int(sys.argv[2]), int(sys.argv[3])
Path(sys.argv[4]).write_text("\n".join(f"{i}: {lines[i]}" for i in range(a, min(b, len(lines)))), encoding="utf-8")
print("wrote", sys.argv[4], "lines", a, b, "of", len(lines))

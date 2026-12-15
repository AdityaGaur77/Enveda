import json, sys
from pathlib import Path
p = Path(sys.argv[1])
d = json.loads(p.read_text(encoding="utf-8"))
s = json.dumps(d, indent=1)
print(s[: int(sys.argv[2]) if len(sys.argv) > 2 else 4000])

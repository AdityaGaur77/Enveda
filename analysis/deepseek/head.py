import sys
from pathlib import Path

p = Path(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
for line in p.read_text(encoding="utf-8", errors="replace").splitlines()[:n]:
    print(line)

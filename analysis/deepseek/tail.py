import sys
from pathlib import Path

p = Path(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
print("\n".join(lines[-n:]))
print("[total lines]", len(lines), "[bytes]", p.stat().st_size)

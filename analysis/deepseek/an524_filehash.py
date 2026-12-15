import hashlib, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
for p in sorted((ROOT/"ref_notebooks/1205").glob("*/*.ipynb")):
    b = p.read_bytes()
    print(hashlib.sha1(b).hexdigest()[:12], len(b), p.parent.name[:60])

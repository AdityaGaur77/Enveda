"""Dump the K14 dedup cell and every tautomer/key helper in p521/p524."""
import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")

for rel in ("kaggle/p524/casmi26-p524.ipynb", "kaggle/p521/casmi26-p521.ipynb"):
    nb = json.loads((ROOT / rel).read_text(encoding="utf-8"))
    print("=" * 30, rel)
    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if re.search(r"K14|tautomer|Tautomer|_ckey|key14|MolToInchiKey|RemoveStereo", src):
            print(f"\n--- cell {i} ({len(src.splitlines())} lines)\n{src[:4000]}")

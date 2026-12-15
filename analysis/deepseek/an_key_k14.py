"""Dump cells that reference the K14 dedup knob and print the dedup function."""
import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
p = ROOT / "kaggle/p524/casmi26-p524.ipynb"
nb = json.loads(p.read_text(encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    if c.get("cell_type") != "code":
        continue
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    if "ENABLE_K14_DEDUP" in src or "K14_" in src:
        print("=" * 20, "cell", i, len(src.splitlines()), "lines")
        print(src[:6000])

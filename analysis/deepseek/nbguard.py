import json
import re
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
lines = "\n".join("".join(c["source"]) for c in nb["cells"]).splitlines()

for pat in [r"def _fw_budget", r"TIME_GUARD_HOURS", r"SESSION", r"START", r"Is_RERUN|IS_RERUN",
            r"_fw_site|_FW_SITE", r"def _fw_meta"]:
    print("=" * 20, pat)
    for i, l in enumerate(lines):
        if re.search(pat, l):
            print(f"{i:6d} {l.strip()[:200]}")

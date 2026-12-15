import re
from pathlib import Path

src = Path(r"analysis/deepseek/work/nb_cell7.py").read_text(encoding="utf-8")
print("starts:", src[:400].replace("\n", " | "))
keys = re.findall(r"MODULES\[['\"]([^'\"]+)['\"]\]\s*=", src)
print("keys", keys)

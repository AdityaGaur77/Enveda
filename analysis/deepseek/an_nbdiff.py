import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
a = json.loads((ROOT / "kaggle/p514-analog/casmi26-p514-analog.ipynb").read_text(encoding="utf-8"))
b = json.loads((ROOT / "analysis/deepseek/casmi26-p514-analog-cold.ipynb").read_text(encoding="utf-8"))
diff = [i for i, (x, y) in enumerate(zip(a["cells"], b["cells"])) if "".join(x["source"]) != "".join(y["source"])]
print("changed cells", diff, "cells", len(a["cells"]), len(b["cells"]))
print("metadata equal", a.get("metadata") == b.get("metadata"), "nbformat", a.get("nbformat"), b.get("nbformat"))
s = "".join(b["cells"][diff[0]]["source"])
i = s.index("def _analog_pass")
print(s[i - 120:i + 900])
print("...")
j = s.index("anchors, gated_out")
print(s[j - 120:j + 1050])

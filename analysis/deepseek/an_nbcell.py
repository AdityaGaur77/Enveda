import json
import sys
from pathlib import Path

p = Path(r"kaggle/p514-analog/casmi26-p514-analog.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
i = int(sys.argv[1])
src = "".join(nb["cells"][i]["source"])
out = Path(sys.argv[2])
out.write_text(src, encoding="utf-8")
print("wrote", out, len(src), "chars")

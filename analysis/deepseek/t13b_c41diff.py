import difflib
import glob
import json
from pathlib import Path

R = Path(r"C:/Users/adity/Downloads/Enveda")


def cell41(d):
    p = glob.glob(str(R / d / "*.ipynb"))[0]
    nb = json.load(open(p, encoding="utf8"))
    return "\n".join(nb["cells"][41]["source"]).split("\n"), nb


a, nba = cell41("kaggle/p531r2b")
b, nbb = cell41("kaggle/p531wcap")
print("cells", len(nba["cells"]), len(nbb["cells"]))
for line in difflib.unified_diff(a, b, "r2b/c41", "wcap/c41", lineterm="", n=1):
    print(line)

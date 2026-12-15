"""Print the V8 / RR8 / VT_RULE lines of the 0.500-family refs."""
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for tag in ("listenj", "mohit"):
    p = glob.glob(os.path.join(ROOT, "ref_notebooks", "new1130", tag + "*", "*.ipynb"))[0]
    nb = json.load(open(p, encoding="utf-8"))
    print("=" * 60)
    print(tag)
    for i, c in enumerate(nb["cells"]):
        s = "".join(c.get("source", "")) if isinstance(c.get("source"), list) else c.get("source", "")
        for ln in s.split("\n"):
            if re.match(r"^\s*(V8|RR8|VT_RULE|COMMIT_MODE|_NPX_ALT_MIN|NPX_ALT_MIN)\b", ln):
                print("  [%d] %s" % (i, ln[:160]))

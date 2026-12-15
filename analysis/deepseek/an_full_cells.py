"""Dump cell index/size/first line for a notebook, or extract one cell."""
import json
import sys
from pathlib import Path

nb_path = Path(sys.argv[1])
nb = json.loads(nb_path.read_text(encoding="utf-8"))
if len(sys.argv) == 2:
    print("cells", len(nb["cells"]))
    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"])
        head = src.split("\n")[0][:120]
        print(f"{i:3d} {c['cell_type'][:4]} {len(src):7d} {head}")
else:
    i = int(sys.argv[2])
    src = "".join(nb["cells"][i]["source"])
    if len(sys.argv) > 3:
        out = Path(sys.argv[3])
        out.write_text(src, encoding="utf-8")
        print("wrote", out, len(src))
    else:
        print(src)

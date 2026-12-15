import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
for p in sorted((ROOT/"ref_notebooks/1205").glob("*/*.ipynb")):
    nb = json.loads(p.read_text(encoding="utf-8"))
    nout = 0
    txt = []
    for c in nb["cells"]:
        for o in c.get("outputs", []) or []:
            nout += 1
            t = o.get("text") or (o.get("data") or {}).get("text/plain") or ""
            if isinstance(t, list):
                t = "".join(t)
            if t:
                txt.append(t)
    print(f"{p.parent.name[:50]:52s} cells={len(nb['cells']):3d} outputs={nout:4d} txtchars={sum(len(t) for t in txt)}")
    if txt:
        print("   ", " | ".join(x.strip().replace("\n", " ")[:120] for x in txt[:3]))

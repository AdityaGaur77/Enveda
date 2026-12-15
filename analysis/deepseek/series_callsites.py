import json, re
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
nb = json.loads((R/"kaggle/p514-kz/casmi26-p514-kz.ipynb").read_text(encoding="utf-8"))
cells = nb["cells"]
for i, c in enumerate(cells):
    s = "".join(c["source"])
    hits = []
    for pat in ("_NNET_ON", "_NNET_LAM", "n035net", "n1c", "SLOTS_GENTLE", "SLOTS_AGG", "PC_N1", "pc_rank"):
        if pat in s:
            hits.append(pat)
    if hits:
        print(i, c["cell_type"], len(s), hits, "|", s.strip().split("\n")[0][:100])

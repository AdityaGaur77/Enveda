"""Show where the suspicious 'retired' tokens really live in kz (embedded blobs vs plain lines)."""
import json, re
from pathlib import Path

NB = Path(r"kaggle/p514-kz/casmi26-p514-kz.ipynb")
nb = json.loads(NB.read_text(encoding="utf-8"))
cells = ["".join(c.get("source", "")) for c in nb["cells"] if c.get("cell_type") == "code"]

PATS = ["n_analog", "PROMO", "METHOD_GAP|gap_weight|GAP_W", "shield", "licen", "MetFrag", "metfrag"]
for pat in PATS:
    print(f"\n===== /{pat}/")
    for ci, s in enumerate(cells):
        for m in re.finditer(pat, s):
            ln = s[:m.start()].count("\n")
            line = s.splitlines()[ln]
            if len(line) > 300:            # huge embedded module string; show a window around the token
                col = m.start() - s.rfind("\n", 0, m.start()) - 1
                print(f"  cell {ci:2d} len={len(line)} ...{line[max(0,col-90):col+90]}...")
            else:
                print(f"  cell {ci:2d} line{ln}: {line.strip()[:160]}")

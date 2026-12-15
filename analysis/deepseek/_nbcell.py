import json
import os
import sys

ROOT = r"C:\Users\adity\Downloads\Enveda"
nb_path = os.path.join(ROOT, "kaggle", "p514-kz", "casmi26-p514-kz.ipynb")
nb = json.load(open(nb_path, encoding="utf-8"))
i = int(sys.argv[1])
out = sys.argv[2]
src = "".join(nb["cells"][i]["source"])
open(out, "w", encoding="utf-8", newline="\n").write(src)
print(f"cell {i}: {len(src)} B -> {out}")

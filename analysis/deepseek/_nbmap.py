import json
import os

ROOT = r"C:\Users\adity\Downloads\Enveda"
nb_path = os.path.join(ROOT, "kaggle", "p514-kz", "casmi26-p514-kz.ipynb")
print("exists:", os.path.exists(nb_path))
nb = json.load(open(nb_path, encoding="utf-8"))
print("cells:", len(nb["cells"]))
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    head = " | ".join(src.splitlines()[:2])[:150]
    print(f"[{i:2d}] {c['cell_type']:8s} {len(src):>7}B  {head}")

# IDEAS2-glm probe: what does the 78-arms notebook actually store?
import json, os, re
root = r"C:\Users\adity\Downloads\Enveda"
nb_path = os.path.join(root, "ref_notebooks", "1203",
                       "casmi26-0-521-what-moved-the-board-78-arms",
                       "casmi26-0-521-what-moved-the-board-78-arms.ipynb")
nb = json.load(open(nb_path, encoding="utf-8"))
print("cells:", len(nb["cells"]))
kinds = {}
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    k = c.get("cell_type")
    kinds[k] = kinds.get(k, 0) + 1
    if any(w in src for w in ["LB", "score", "arm", "0.52", "0.51"]):
        head = src[:300].replace("\n", " | ")
        print(f"--- cell {i} ({k}, {len(src)} ch): {head}")
print("kinds:", kinds)

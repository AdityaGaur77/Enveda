import ast, base64, json
from pathlib import Path

NBS = {
    "kz": Path(r"kaggle/p514-kz/casmi26-p514-kz.ipynb"),
    "e365": Path(r"ref_notebooks/p514/casmi26-exp365-parent512-icegl065-r1lock/casmi26-exp365-parent512-icegl065-r1lock.ipynb"),
}

def grab(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    cell = next("".join(c["source"]) for c in nb["cells"]
                if c["cell_type"] == "code" and "_VT_FILES" in "".join(c["source"]))
    i = cell.index("_VT_FILES = {")
    j = i + len("_VT_FILES = ")
    depth = 0
    for k in range(j, len(cell)):
        if cell[k] == "{":
            depth += 1
        elif cell[k] == "}":
            depth -= 1
            if depth == 0:
                end = k + 1
                break
    return cell, cell[j:end]

for tag, p in NBS.items():
    cell, body = grab(p)
    d = ast.literal_eval(body)
    print(tag, "cell", len(cell), "keys", list(d))
    for k, v in d.items():
        print("  ", k, type(v).__name__, len(v) if hasattr(v, "__len__") else "", repr(v[:40]))

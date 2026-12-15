"""Write both notebooks' VT cell source, plus the decoded embedded modules, for diffing."""
import ast, base64, json
from pathlib import Path

OUT = Path(r"analysis/deepseek/work/parent512")
OUT.mkdir(parents=True, exist_ok=True)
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
    d = ast.literal_eval(cell[j:end])
    return cell, d

for tag, p in NBS.items():
    cell, d = grab(p)
    (OUT / f"{tag}_vtcell.py").write_text(cell, encoding="utf-8")
    for name, content in d.items():
        src = content
        if name.endswith(".py") and not content.lstrip().startswith(('"""', "import", "from", "#")):
            src = base64.b64decode(content).decode("utf-8")
        (OUT / f"{tag}_{name}").write_text(src, encoding="utf-8")
    print(tag, "cell", len(cell), "modules", {n: len(v) for n, v in d.items()})

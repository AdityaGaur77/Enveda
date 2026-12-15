"""Extract plain-source VT_*_PY module literals via ast (jtheyogi / rishabh style cells)."""
import ast, glob, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "analysis", "deepseek", "work")
NAME = {"VT_CORE_PY": "vt_core.py", "VT_RUNNER_PY": "vt_runner.py",
        "VT_KIT_FEATURES_PY": "vt_kit_features.py", "VT_KIT_MODEL_PY": "vt_kit_model.py"}

for tag in ("jtheyogi", "rishabh"):
    p = glob.glob(os.path.join(ROOT, "ref_notebooks", "new1130", tag + "*", "*.ipynb"))[0]
    nb = json.load(open(p, encoding="utf-8"))
    d = os.path.join(OUT, "vtsrc_" + tag)
    os.makedirs(d, exist_ok=True)
    got = {}
    for c in nb["cells"]:
        if c.get("cell_type") != "code":
            continue
        s = c.get("source", "")
        s = "".join(s) if isinstance(s, list) else s
        try:
            tree = ast.parse(s)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                nm = node.targets[0].id
                if nm in NAME and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    got[nm] = node.value.value
                    open(os.path.join(d, NAME[nm]), "w", encoding="utf-8", newline="\n").write(node.value.value)
    print(tag, {k: len(v) for k, v in got.items()})

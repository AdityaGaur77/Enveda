import ast
import re
from pathlib import Path

src = Path(r"analysis/deepseek/work/nb_cell7.py").read_text(encoding="utf-8")
# src is a python file that defines MODULES = {...}; parse it
tree = ast.parse(src)
mods = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "MODULES":
        mods = ast.literal_eval(node.value)
print("modules", list(mods))
if "neural_scores.py" in mods:
    Path(r"analysis/deepseek/work/neural_scores.py").write_text(mods["neural_scores.py"], encoding="utf-8")
    print("neural_scores chars", len(mods["neural_scores.py"]))

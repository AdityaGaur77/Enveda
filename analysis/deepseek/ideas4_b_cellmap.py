from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
NB = ROOT / "kaggle" / "p524" / "casmi26-p524.ipynb"
DECODED = ROOT / "analysis" / "outside" / "p524_decoded"

nb = json.loads(NB.read_text(encoding="utf-8"))
print("notebook cells", len(nb["cells"]))
code_index = 0
for json_index, cell in enumerate(nb["cells"]):
    source = "".join(cell.get("source", []))
    first = next((line for line in source.splitlines() if line.strip()), "")
    print(f"json={json_index} code={code_index if cell['cell_type'] == 'code' else '-'} type={cell['cell_type']} chars={len(source)} first={first[:100]}")
    marker = ""
    for name, needle in (
        ("NPX", "def npx_keyer"),
        ("NPF", "def npf_train"),
        ("E180X", "def ex_keyer"),
    ):
        if needle in source:
            marker += " " + name
    if marker or any(name in source for name in ("npx_run", "npf_run", "ex_run")):
        print(f"json={json_index} code={code_index if cell['cell_type'] == 'code' else '-'} type={cell['cell_type']} marker={marker.strip()} chars={len(source)}")
        for line_number, line in enumerate(source.splitlines(), 1):
            if any(needle in line for needle in ("def npx_keyer", "def npx_reorder", "def npx_run", "tab = [key", "def npf_train", "def npf_run", "k = Chem.MolToInchiKey", "def ex_keyer", "def ex_reorder", "def ex_run", "keys = [key")):
                print(f"  source line {line_number}: {line}")
    if cell["cell_type"] == "code":
        code_index += 1

for filename, needle in (("cell_23.py", "def npx_keyer"), ("cell_24.py", "def npf_train"), ("cell_25.py", "def ex_keyer")):
    text = (DECODED / filename).read_text(encoding="utf-8")
    for line_number, line in enumerate(text.splitlines(), 1):
        if needle in line or (filename == "cell_23.py" and line_number in (92, 205, 258)) or (filename == "cell_24.py" and line_number in (140, 147, 148)) or (filename == "cell_25.py" and line_number in (62, 74, 75, 122, 124, 125)):
            print(f"{filename}:{line_number}: {line}")

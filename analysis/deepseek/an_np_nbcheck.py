"""Read-only identity check for the shipped analogue cell used by AN-NP."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
nb = json.loads((HERE / "casmi26-p514-kz.analog.ipynb").read_text(encoding="utf-8"))
code = [c for c in nb["cells"] if c.get("cell_type") == "code"]
source = "".join(code[-1].get("source", [])).encode("utf-8")
print("notebook_code_cells", len(code))
print("last_cell_sha256", hashlib.sha256(source).hexdigest())
print("last_cell_bytes", len(source))
for name in ("analog_cell.py", "work/analog_cell_shipped.py"):
    blob = (HERE / name).read_bytes()
    print(name, "bytes", len(blob), "sha256", hashlib.sha256(blob).hexdigest(), "same", blob == source)
compile(source, "<shipped-analog-last-cell>", "exec")
print("last_cell_compiles", True)

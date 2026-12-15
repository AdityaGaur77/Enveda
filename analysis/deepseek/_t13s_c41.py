import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
p = next((ROOT / "kaggle/p531wcap").glob("*.ipynb"))
nb = json.loads(p.read_text(encoding="utf8"))
print("".join(nb["cells"][41]["source"]))

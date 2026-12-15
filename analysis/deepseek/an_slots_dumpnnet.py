import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
nb = json.loads((ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb").read_text(encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    if "def build_spectra" in src or "def load_library" in src:
        print("=== cell", i, "len", len(src))
        print(src[:9000])

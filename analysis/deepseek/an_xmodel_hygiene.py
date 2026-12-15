"""AN-XMODEL hygiene: duplicate metric identities inside the submitted 25-lists?"""
import json
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
from f47 import canonicalize_smiles_to_ik14  # noqa: E402

W = Path(__file__).parent / "work"
D = json.loads((W / "an_xmodel_bench.json").read_text(encoding="utf-8"))
dup = 0
for r in D["rows"]:
    ids = [canonicalize_smiles_to_ik14(s) for s in r["ship"]]
    if len(set(ids)) != len(ids):
        dup += 1
print("molecules with duplicate metric identities inside the 25-list:", dup, "/", len(D["rows"]))

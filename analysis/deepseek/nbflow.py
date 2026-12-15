import json, re
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
src = "\n".join("".join(c["source"]) for c in nb["cells"])
lines = src.splitlines()

print("== function defs ==")
for i, l in enumerate(lines):
    if re.match(r"\s*(def |class )", l):
        print(f"{i:6d} {l[:130]}")

print("\n== submission writing ==")
for i, l in enumerate(lines):
    if re.search(r"to_csv|submission\.csv|SUBMISSION", l):
        print(f"{i:6d} {l[:150]}")

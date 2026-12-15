from pathlib import Path

p = Path(r"analysis/deepseek/work/parent512/diff_vtcell.py.txt")
for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
    print(f"{i:3d} {ln[:130]}")

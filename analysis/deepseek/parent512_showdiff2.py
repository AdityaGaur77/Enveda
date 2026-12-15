from pathlib import Path

for name in ("diff_vt_core.py.txt", "diff_vt_runner.py.txt"):
    print("=" * 20, name)
    lines = Path(r"analysis/deepseek/work/parent512", name).read_text(encoding="utf-8").splitlines()
    for i, ln in enumerate(lines, 1):
        print(f"{i:3d} {ln[:170]}")

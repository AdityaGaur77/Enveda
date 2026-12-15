import sys
from pathlib import Path
for name in ["an_pair", "an_veto", "an_calib", "an_delta", "an_order", "an_gate", "an_key_prereg"]:
    p = Path("analysis/deepseek") / f"{name}.md"
    print("=" * 25, name)
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in lines[:14]:
        print(ln)

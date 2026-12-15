import pathlib

for name in ("tta_feasibility.md", "topn.md", "next10.md", "big_fusion.md", "ms2forge_feasibility.md"):
    p = pathlib.Path("analysis/deepseek") / name
    if not p.exists():
        print(f"===== {name} MISSING =====")
        continue
    txt = p.read_text(encoding="utf-8", errors="replace")
    print(f"===== {name} ({len(txt)} chars) =====")
    print(txt[:1400])
    print()

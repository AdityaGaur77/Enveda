import pathlib

for name in ("big_depth.md", "big_class3.md", "big_posiso.md", "big_isomer.md", "big_presence.md", "big_identity.md"):
    p = pathlib.Path("analysis/deepseek") / name
    if not p.exists():
        print(f"===== {name} MISSING =====")
        continue
    txt = p.read_text(encoding="utf-8", errors="replace")
    print(f"===== {name} ({len(txt)} chars) =====")
    print(txt[:2500])
    print()

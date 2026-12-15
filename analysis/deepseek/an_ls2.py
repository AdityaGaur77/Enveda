from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
for base in (ROOT / "work", ROOT / "analysis/deepseek/work"):
    print("==", base)
    if not base.exists():
        print("missing")
        continue
    for p in sorted(base.iterdir()):
        if "v66" in p.name or "sim" in p.name.lower():
            print("  ", p.name, "dir" if p.is_dir() else p.stat().st_size)

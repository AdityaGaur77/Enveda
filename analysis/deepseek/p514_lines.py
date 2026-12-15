from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\p514\work")
for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    f = d / "c25.py"
    if not f.exists():
        f = d / "c26.py"
    if not f.exists():
        f = d / "c32.py"
    t = f.read_text(encoding="utf-8")
    print(f"{d.name:52s} {f.name} chars={len(t):6d} lines={len(t.splitlines()):4d}")

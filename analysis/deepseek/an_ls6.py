from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
D = ROOT / "analysis/deepseek"
W = ROOT / "work"
print("== an_*.py")
for p in sorted(D.glob("an*.py")):
    print("  ", p.name, p.stat().st_size)
print("== work/an*")
for p in sorted(W.glob("an*")):
    if p.is_dir():
        print("  ", p.name, "dir", [q.name for q in sorted(p.iterdir())][:12])
    else:
        print("  ", p.name, p.stat().st_size)
print("== work/*analog*")
for p in sorted(W.glob("*analog*")):
    print("  ", p.name, "dir" if p.is_dir() else p.stat().st_size)
print("== work/analog dir")
d = W / "analog"
if d.exists():
    for p in sorted(d.iterdir()):
        print("  ", p.name, p.stat().st_size if p.is_file() else "dir")

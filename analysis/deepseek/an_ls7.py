from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
print("== analysis/deepseek/work (dirs)")
for p in sorted(W.iterdir()):
    if p.is_dir():
        n = len(list(p.iterdir()))
        print(f"   {p.name:28s} dir  {n} entries")
print("== work/anlib")
d = W / "anlib"
if d.exists():
    for p in sorted(d.iterdir()):
        print("   ", p.name, p.stat().st_size)
print("== loose work files an*")
for p in sorted(W.glob("an*")):
    print("   ", p.name, p.stat().st_size if p.is_file() else "dir")

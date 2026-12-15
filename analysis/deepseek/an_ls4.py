from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
print("== analysis/deepseek md")
for p in sorted((ROOT / "analysis/deepseek").glob("*.md")):
    print("  ", p.name, p.stat().st_size)
print("== kaggle")
for p in sorted((ROOT / "kaggle").iterdir()):
    print("  ", p.name, "dir" if p.is_dir() else p.stat().st_size)
print("== kaggle/p514-analog")
d = ROOT / "kaggle/p514-analog"
if d.exists():
    for p in sorted(d.iterdir()):
        print("  ", p.name, p.stat().st_size)

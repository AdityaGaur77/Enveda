from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
d = ROOT / "analysis/deepseek/work/anlib"
for p in sorted(d.iterdir()):
    print(p.name, p.stat().st_size)
print("build.log:")
print((d / "build.log").read_text(errors="replace"))

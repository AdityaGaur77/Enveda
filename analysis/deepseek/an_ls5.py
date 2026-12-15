from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
mp = ROOT / "work/msgpt"
print("== work/msgpt")
for p in sorted(mp.iterdir()):
    print("  ", p.name, p.stat().st_size)
print("== any *sim*_test.parquet under work")
for p in sorted(ROOT.glob("work/**/*sim*_test.parquet")):
    print("  ", p.relative_to(ROOT), p.stat().st_size)
print("== other test.parquet under work")
n = 0
for p in sorted(ROOT.glob("work/**/test.parquet")):
    print("  ", p.relative_to(ROOT), p.stat().st_size)
    n += 1
    if n > 40:
        break
print("== kaggle v66-sim dirs")
for k in range(6):
    d = ROOT / f"kaggle/v66-sim{k}"
    if d.exists():
        print("  ", d.name, [q.name for q in sorted(d.iterdir())][:10])

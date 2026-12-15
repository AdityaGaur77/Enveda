from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
for p in sorted(ROOT.glob("work/**/*.parquet")):
    s = str(p).lower()
    if any(k in s for k in ("sim", "test", "synth")):
        print(p.relative_to(ROOT), round(p.stat().st_size / 1e6, 1), "MB")

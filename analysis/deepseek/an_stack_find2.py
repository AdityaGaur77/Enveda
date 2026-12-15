from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
keys = ("sim", "spectra", "spectrum")
for p in sorted(ROOT.glob("work/**/*")):
    if not p.is_file():
        continue
    s = str(p).lower()
    n = p.stat().st_size
    if n > 2e6 and any(k in s for k in keys) and not any(x in s for x in ("venv", "site-packages", "klogs")):
        print(p.relative_to(ROOT), round(n / 1e6, 1), "MB")

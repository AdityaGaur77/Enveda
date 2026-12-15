import zipfile
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
z = ROOT / "data" / "enveda-CASMI26-molecule-id-mass-spectra.zip"
with zipfile.ZipFile(z) as zf:
    names = zf.namelist()
    print("entries", len(names))
    for n in names[:20]:
        info = zf.getinfo(n)
        print("  ", n, info.file_size)

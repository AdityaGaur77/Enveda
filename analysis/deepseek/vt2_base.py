import os
from pathlib import Path
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
for p in ["kaggle/a511-nist/kernel-metadata.json", "kaggle/a511-nist/casmi26-a511-nist.ipynb",
          "kaggle/a511-nist-nofill/casmi26-a511-nist-nofill.ipynb", "kaggle/p500/kernel-metadata.json"]:
    q = ROOT / p
    print(p, q.exists(), q.stat().st_size if q.exists() else "")
print(open(ROOT / "kaggle/a511-nist/kernel-metadata.json").read()[:600])

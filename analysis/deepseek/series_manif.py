import json, glob, os
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
for p in sorted((R/"work").glob("out_v66-sim*/run_manifest.json")):
    print("==", p)
    print(p.read_text(encoding="utf-8")[:1500])
print("\n--- c03s candidates")
for p in glob.glob(str(R/"kaggle/**/c03s.py"), recursive=True):
    print(p, os.path.getsize(p))
print("\n--- sim data files")
for pat in ("**/*sim*spectra*", "**/*sim*.parquet", "**/hardbench/*.parquet"):
    for p in glob.glob(str(R/pat), recursive=True)[:20]:
        print(p, os.path.getsize(p))

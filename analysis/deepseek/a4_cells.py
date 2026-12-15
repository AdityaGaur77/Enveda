import json, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
cells = json.load(open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_an524_cells.json", encoding="utf-8"))
print(type(cells), len(cells) if hasattr(cells, "__len__") else "")
kws = ["collision_energy", "ionization_mode", "instrument_type", "adduct", "ms2_normalized",
       "groupby", "test.parquet", "M+Na", "CH2O2", "HCOO", "merged"]
if isinstance(cells, dict):
    items = cells.items()
else:
    items = [(str(i), c) for i, c in enumerate(cells)]
for name, src in items:
    if not isinstance(src, str):
        continue
    hits = sorted({k for k in kws if k in src})
    if hits:
        print(f"--- {name} len={len(src)} hits={hits}")

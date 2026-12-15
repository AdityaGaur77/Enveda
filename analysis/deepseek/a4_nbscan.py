import json, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

NB = r"C:\Users\adity\Downloads\Enveda\kaggle\p524\casmi26-p524.ipynb"
nb = json.load(open(NB, encoding="utf-8"))
kws = ["collision_energy", "ionization_mode", "instrument_type", "adduct", "ms2_normalized", "ms2_mzs",
       "spectrum_id", "merged", "test.parquet", "groupby", "M+Na", "M+NH4", "M+K", "M+Cl", "CH2O2", "HCOO",
       "formate", "neutral loss", "neg", "negative"]
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    hits = sorted({k for k in kws if k in src})
    if hits:
        first = src.strip().splitlines()
        head = first[0][:100] if first else ""
        print(f"cell {i:3d} [{c['cell_type']:8s}] hits={hits} | {head}")

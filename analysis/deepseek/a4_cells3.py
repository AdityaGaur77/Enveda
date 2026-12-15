import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
cells = json.load(open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_an524_cells.json", encoding="utf-8"))
src = cells["p521"]
kws = ["collision_energy", "ionization_mode", "instrument", "adduct", "ms2_normalized", "groupby",
       "test.parquet", "M+Na", "CH2O2", "HCOO", "merged", "spectrum"]
for i, c in enumerate(src):
    s = c.get("source", "") if isinstance(c, dict) else str(c)
    if isinstance(s, list):
        s = "".join(s)
    hits = sorted({k for k in kws if k in s})
    first = s.strip().splitlines()[0][:90] if s.strip() else ""
    print(i, len(s), hits, "|", first)

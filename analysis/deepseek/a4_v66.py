import re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
src = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_v66ag_cell7.py", encoding="utf-8").read()
kws = ["collision_energy", "ionization_mode", "instrument", "adduct", "ms2_normalized", "groupby",
       "test.parquet", "M+Na", "CH2O2", "HCOO", "merged", "spectrum", "base_peak", "ms2_mzs"]
for k in kws:
    print(f"{k}: {src.count(k)}")
print("=" * 80)
# show context of each adduct / spectra-grouping use
for m in re.finditer(r"adduct|ms2_mzs|ms2_normalized|groupby|collision_energy|ionization_mode", src):
    a = max(0, m.start() - 100)
    b = min(len(src), m.end() + 140)
    print("…", src[a:b].replace("\n", " ⏎ ")[:260], "…")
    print("-" * 60)

import re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
src = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_v66ag_cell5.py", encoding="utf-8").read()
for m in re.finditer(r"collision_energy|ionization_mode|adduct|ms2_mzs|ms2_normalized|precursor", src):
    a = max(0, m.start() - 150)
    b = min(len(src), m.end() + 220)
    print("…", src[a:b].replace("\n", " ⏎ ")[:380], "…")
    print("-" * 70)

import sys, glob
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for p in sorted(glob.glob(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_up\*.py")):
    s = open(p, encoding="utf-8", errors="replace").read()
    n = s.count("FROZEN_B64")
    if n:
        i = s.find("FROZEN_B64")
        print(p.split("\\")[-1], n, "first at", i)

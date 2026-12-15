import sys, glob
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for p in sorted(glob.glob(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_up\*.py")):
    s = open(p, encoding="utf-8", errors="replace").read()
    key = "'te'"          # plain
    key2 = "\\'te\\'"     # escaped inside module strings
    n1 = s.count(key)
    n2 = s.count(key2)
    print(p.split("\\")[-1], len(s), "plain:", n1, "escaped:", n2)

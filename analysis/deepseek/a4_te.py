import re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
src = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_v66ag_cell5.py", encoding="utf-8").read()
pats = [r"\bte\s*=", r"scope\[.te.\]", r"read_parquet\(.test", r"every", r"selection rule", r"n_ce", r"collision"]
for p in pats:
    for m in re.finditer(p, src):
        a = max(0, m.start() - 200)
        b = min(len(src), m.end() + 300)
        print(f"### pattern {p}")
        print("…", src[a:b].replace("\\n", " ⏎ ")[:520], "…")
        print("-" * 70)

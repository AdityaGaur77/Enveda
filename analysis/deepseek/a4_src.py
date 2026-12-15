import re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
s = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_up\cell07.py", encoding="utf-8", errors="replace").read()
for p in [r"source\s*=\s*[^,;)]{0,120}", r"json\.loads\(source", r"frozen_pipeline|pipeline_source|FROZEN_SRC|_p2s"]:
    for m in list(re.finditer(p, s))[:8]:
        a = max(0, m.start() - 120)
        b = min(len(s), m.end() + 260)
        print("==", p, "==")
        print("…", s[a:b].replace("\\n", " | ")[:420], "…")
        print("-" * 60)

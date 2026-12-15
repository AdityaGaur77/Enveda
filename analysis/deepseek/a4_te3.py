import re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
src = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_v66ag_cell5.py", encoding="utf-8").read()
# the decoded file contains escaped sources: find \\u0027te\\u0027 style or \'te\' occurrences
for pat in [r"\\'te\\'", r"'te'", r"\['te", r"te=te", r"['\"]te['\"]\]?\s*[:=]"]:
    ms = list(re.finditer(pat, src))
    print(pat, len(ms))
    for m in ms[:6]:
        a = max(0, m.start() - 120)
        b = min(len(src), m.end() + 250)
        print("   …", src[a:b].replace("\\n", " | ")[:350], "…")

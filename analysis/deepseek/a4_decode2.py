import re, sys, base64, lzma
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
s = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_cell9_head.txt", encoding="utf-8").read()
m = re.search(r"_v66ag_b85decode\('([^']+)'\)", s)
print("match:", bool(m))
if m:
    body = lzma.decompress(base64.b85decode(m.group(1))).decode("utf-8", "replace")
    out = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_v66ag_cell7.py"
    open(out, "w", encoding="utf-8").write(body)
    print("decoded", len(body), "->", out)

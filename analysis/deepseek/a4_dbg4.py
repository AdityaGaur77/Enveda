import re, sys, base64, lzma
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
s = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_cell9_head.txt", encoding="utf-8").read()
i = s.find("b85decode(")
blob_start = i + 11
end = s.find("')", blob_start)
blob = s[blob_start:end]
print("blob len", len(blob), "apostrophes inside:", blob.count("'"))
# maybe regex failed due to a literal ' inside; try greedy up to LAST ')
end = s.find("')", blob_start)
blob2 = s[blob_start:end]
m = (blob2, None)
print("greedy match:", bool(m))
if m:
    body = lzma.decompress(base64.b85decode(m[0])).decode("utf-8", "replace")
    out = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_v66ag_cell7.py"
    open(out, "w", encoding="utf-8").write(body)
    print("decoded", len(body))

import json, re
p = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\r5train\meta_v11\dataset-metadata.json"
d = json.load(open(p, encoding="utf-8"))
txt = json.dumps(d)
for m in re.finditer(r"(?i)[^\\n]{0,160}(?:T4|P100|hour|minute|wall|GPU time|per epoch)[^\\n]{0,160}", txt):
    print("-", m.group(0)[:320])

import io
import json

nb = json.load(io.open(r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb', encoding='utf-8'))
lines = ''.join(nb['cells'][35]['source']).splitlines()
for i, ln in enumerate(lines):
    if '[ce]' in ln or "['ce']" in ln or '.ce' in ln or 'ce ' in ln and 'ce_arr' not in ln:
        print(i, ln.strip()[:170])
print('---- around first use of ce after 111')
for i in range(111, min(len(lines), 190)):
    print(i, lines[i][:170])

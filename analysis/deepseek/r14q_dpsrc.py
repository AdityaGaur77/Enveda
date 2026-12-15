import json, os, re
K = r'C:\Users\adity\Downloads\Enveda\kaggle'
nb = json.load(open(os.path.join(K, 'p531dp', 'casmi26-p531dp.ipynb'), encoding='utf-8'))
src = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
i = src.find('_DP_SRC')
seg = src[i:i+14000]
# print only lines mentioning guard/weak/slots/accept
for ln in seg.splitlines():
    s = ln.rstrip()
    if re.search(r'guard|weak|slot|accept|fired|ins\b|outs|lib_max|LIB', s, re.I):
        print(s[:200])

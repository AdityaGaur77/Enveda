import json
nb = json.load(open('analysis/formulainj/_frozen/frozen_0465.ipynb', encoding='utf8'))
hits = []
for i, c in enumerate(nb['cells']):
    s = ''.join(c['source'])
    if 'V1FE' in s or 'v1engine' in s:
        hits.append((i, s.count('V1FE'), len(s)))
print(hits)
# look for base64 blobs that contain V1FE
import base64, re
for i, c in enumerate(nb['cells']):
    s = ''.join(c['source'])
    for m in re.finditer(r"([A-Za-z_0-9]+)\s*=\s*'([A-Za-z0-9+/=]{2000,})'", s):
        try:
            raw = base64.b64decode(m.group(2))
        except Exception:
            continue
        if b'V1FE' in raw:
            print('BLOB', i, m.group(1), len(raw))
            open('analysis/formulainj/_frozen/v1engine_src.py', 'wb').write(raw)

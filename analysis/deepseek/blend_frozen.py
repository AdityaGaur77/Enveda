import json, sys, re, base64, zlib
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
nb = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
blob = None
for c in nb['cells']:
    src = ''.join(c.get('source', []))
    m = re.search(r"FROZEN_B64\s*=\s*'([A-Za-z0-9+/=]+)'", src)
    if m:
        blob = m.group(1)
        break
print('blob len', len(blob))
raw = base64.b64decode(blob)
print('raw', len(raw), raw[:4])
try:
    txt = zlib.decompress(raw).decode('utf-8')
except Exception as e:
    print('zlib fail', e)
    txt = raw.decode('utf-8', 'replace')
print('decoded chars', len(txt))
print(txt[:400])
out = Path(sys.argv[2])
out.write_text(txt, encoding='utf-8')
print('wrote', out)

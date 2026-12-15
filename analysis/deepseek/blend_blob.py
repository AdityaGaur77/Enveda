import json, sys, re, hashlib
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
for p in sys.argv[1:]:
    nb = json.loads(Path(p).read_text(encoding='utf-8'))
    print('==', p)
    for i, c in enumerate(nb['cells']):
        src = ''.join(c.get('source', []))
        for m in re.finditer(r"([A-Z0-9_]{3,20})\s*=\s*'([A-Za-z0-9+/=]{5000,})'", src):
            name, blob = m.group(1), m.group(2)
            print(f'  c{i:02d} {name} len={len(blob)} sha256={hashlib.sha256(blob.encode()).hexdigest()[:16]}')
        for m in re.finditer(r"([A-Z0-9_]{3,20})\s*=\s*\"([A-Za-z0-9+/=]{5000,})\"", src):
            name, blob = m.group(1), m.group(2)
            print(f'  c{i:02d} {name} len={len(blob)} sha256={hashlib.sha256(blob.encode()).hexdigest()[:16]}')

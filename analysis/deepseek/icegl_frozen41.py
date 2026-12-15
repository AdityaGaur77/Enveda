import io
import json

p = r'analysis\deepseek\frozen_decoded.py'
nb = json.load(io.open(p, encoding='utf-8', errors='replace'))
src = ''.join(nb['cells'][41].get('source', []))
for i, ln in enumerate(src.split('\n'), 1):
    if 40 <= i <= 80:
        print(f'{i:>4}: {ln}')

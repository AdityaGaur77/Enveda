import io
import json
import sys

p = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\frozen_decoded.py'
a, b = int(sys.argv[1]), int(sys.argv[2])
nb = json.load(io.open(p, encoding='utf-8', errors='replace'))
src = ''.join(nb['cells'][41].get('source', []))
for i, ln in enumerate(src.split('\n'), 1):
    if a <= i <= b:
        print(f'{i:>4}: {ln[:220]}')

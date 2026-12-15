import io
import json

p = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\frozen_decoded.py'
nb = json.load(io.open(p, encoding='utf-8', errors='replace'))
src = ''.join(nb['cells'][41].get('source', []))
lines = src.split('\n')
print('cell 41 lines', len(lines))
for i, ln in enumerate(lines, 1):
    if 58 <= i <= 175:
        print(f'{i:>4}: {ln[:200]}')

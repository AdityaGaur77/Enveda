import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
nb = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
ci = int(sys.argv[2]); a = int(sys.argv[3]); b = int(sys.argv[4])
src = ''.join(nb['cells'][ci].get('source', []))
L = src.splitlines()
for i in range(max(0, a - 1), min(len(L), b)):
    print(f'{i+1}: {L[i]}')

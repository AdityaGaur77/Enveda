import json, re, sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
txt = Path('analysis/deepseek/work/kz_frozen.txt').read_text(encoding='utf-8', errors='replace')
print('chars', len(txt), 'lines', txt.count('\n') + 1)
nb = json.loads(txt)
src = '\n'.join(''.join(c.get('source', '')) for c in nb['cells'])
print('source chars', len(src))
for p in ['ICE_BUDGET', 'GL_BUDGET', 'BASE_ICE', 'FINAL_ICE_FALLBACK', 'ALPHA', 'KRR', 'FINAL_WINDOW', 'GL_ADDUCTS', 'CELL19_ICE']:
    for m in re.finditer(re.escape(p) + r'\s*=\s*[^,\n\)]+', src):
        print(f'  {m.group(0)[:120]}')
        break
# count occurrences
for p in ['ICE_BUDGET', 'GL_BUDGET']:
    print(p, src.count(p))

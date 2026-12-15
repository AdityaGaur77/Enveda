import json, sys
sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open(r'analysis/deepseek/work/patch1130_check.ipynb', encoding='utf-8'))
src = nb['cells'][27]['source']
text = src if isinstance(src, str) else ''.join(src)
lines = text.split('\n')
for a, b in [(168, 182), (219, 235), (283, 294), (317, 328), (369, 380)]:
    print('...')
    for n in range(a - 1, min(b, len(lines))):
        print(f'{n+1}: {lines[n]}')

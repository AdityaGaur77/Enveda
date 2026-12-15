import json, base64, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb'
nb = json.load(open(p, encoding='utf-8'))
src = ''.join(nb['cells'][53]['source'])
i = src.find("_VT_FILES = ")
j = src.find("_vt_rerun =")
assert i > 0 and j > i
ns = {}
exec(src[i:j], ns)  # only the _VT_FILES dict literal
core = base64.b64decode(ns['_VT_FILES']['vt_core.py']).decode('utf-8')
open(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\_r2_vt_core_decoded.py', 'w', encoding='utf-8').write(core)
lines = core.split('\n')
start = next(j for j, l in enumerate(lines) if l.startswith('def merge('))
for j in range(start, min(start + 75, len(lines))):
    print(f'{j+1:4d}: {lines[j]}')

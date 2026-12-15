import io, json, os, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
NB = r'C:\Users\adity\Downloads\Enveda\kaggle\vt509-nist\casmi26-vt509-nist.ipynb'
out = r'C:\Users\adity\AppData\Local\Temp\opencode\nbcells'
os.makedirs(out, exist_ok=True)
nb = json.load(open(NB, encoding='utf8'))
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code':
        continue
    src = ''.join(c['source'])
    open(os.path.join(out, f'c{i:02d}.py'), 'w', encoding='utf8').write(src)
    print(i, len(src), src.splitlines()[0][:100] if src.strip() else '')

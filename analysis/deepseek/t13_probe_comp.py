import json
p = r'C:/Users/adity/Downloads/Enveda/kaggle/p531wcap/casmi26-p531wcap.ipynb'
d = json.load(open(p, encoding='utf8'))
for i, c in enumerate(d['cells']):
    if c['cell_type'] != 'code':
        continue
    s = ''.join(c['source'])
    if 'COMP' in s:
        for line in s.splitlines():
            if 'COMP' in line:
                print(i, '|', line.strip()[:160])

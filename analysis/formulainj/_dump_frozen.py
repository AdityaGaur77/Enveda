import json, os
nb = json.load(open('analysis/formulainj/_frozen/frozen_0465.ipynb', encoding='utf8'))
out = 'analysis/formulainj/_frozen/cells'
os.makedirs(out, exist_ok=True)
for i, c in enumerate(nb['cells']):
    ext = 'md' if c['cell_type'] == 'markdown' else 'py'
    open(os.path.join(out, 'f%02d.%s' % (i, ext)), 'w', encoding='utf8').write(''.join(c['source']))
print('ok')

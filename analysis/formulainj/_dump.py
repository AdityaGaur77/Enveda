import json, sys, os
src = sys.argv[1]
out = sys.argv[2]
nb = json.load(open(src, encoding='utf8'))
os.makedirs(out, exist_ok=True)
rows = []
for i, c in enumerate(nb['cells']):
    s = ''.join(c['source'])
    ext = 'md' if c['cell_type'] == 'markdown' else 'py'
    p = os.path.join(out, 'c%02d.%s' % (i, ext))
    open(p, 'w', encoding='utf8').write(s)
    rows.append('%02d %-3s %6d  %s' % (i, ext, len(s), s.split('\n')[0][:110]))
open(os.path.join(out, '_index.txt'), 'w', encoding='utf8').write('\n'.join(rows))
print(len(nb['cells']), 'cells ->', out)

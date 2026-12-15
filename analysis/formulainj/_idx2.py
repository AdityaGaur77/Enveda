import json, sys, os
p = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else None
nb = json.load(open(p, encoding='utf8'))
lines = ['cells: %d' % len(nb['cells'])]
for i, c in enumerate(nb['cells']):
    s = ''.join(c['source'])
    lines.append('%02d %-3s %7d  %s' % (i, c['cell_type'], len(s), s.split('\n')[0][:110]))
txt = '\n'.join(lines)
if out:
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, '_p500_index.txt'), 'w', encoding='utf8').write(txt)
    for i, c in enumerate(nb['cells']):
        ext = 'md' if c['cell_type'] == 'markdown' else 'py'
        open(os.path.join(out, 'p%02d.%s' % (i, ext)), 'w', encoding='utf8').write(''.join(c['source']))
print(txt.encode('ascii', 'replace').decode())

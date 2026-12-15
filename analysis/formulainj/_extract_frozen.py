import ast, base64, json, os
src = open('analysis/formulainj/_cells/c15.py', encoding='utf8').read()
tree = ast.parse(src)
vals = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) in ('FROZEN_B64', 'FROZEN_SHA256'):
        vals[node.targets[0].id] = ast.literal_eval(node.value)
raw = base64.b64decode(vals['FROZEN_B64'])
out = 'analysis/formulainj/_frozen/frozen_0465.ipynb'
open(out, 'wb').write(raw)
nb = json.loads(raw.decode('utf8'))
lines = ['frozen cells: %d  bytes %d' % (len(nb['cells']), len(raw))]
for i, c in enumerate(nb['cells']):
    s = ''.join(c['source'])
    lines.append('%02d %-4s %6d  %s' % (i, c['cell_type'], len(s), s.split('\n')[0][:100]))
open('analysis/formulainj/_frozen/frozen_index.txt', 'w', encoding='utf8').write('\n'.join(lines))
print(lines[0])

import ast
import base64
import json
import re
import zlib

nb = json.load(open('analysis/formulainj/_patched_preview.ipynb', encoding='utf8'))
for c in nb['cells']:
    s = ''.join(c['source'])
    if re.search(r"FROZEN_B64\s*=\s*['\"]", s):
        vals = {}
        for node in ast.parse(s).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ('FROZEN_B64', 'FROZEN_SHA256'):
                    vals[node.targets[0].id] = ast.literal_eval(node.value)
        break
fr = json.loads(base64.b64decode(vals['FROZEN_B64']).decode('utf8'))
cells = [''.join(c['source']) for c in fr['cells']]
i = next(k for k, s in enumerate(cells) if s.startswith("'''all molecules -> base lists"))
stub = cells[i - 1]
blob = re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", stub).group(1)
same = zlib.decompress(base64.b64decode(blob)).decode('utf8') == open('analysis/formulainj/fi_cell.py', encoding='utf8').read()
print('cells', len(cells), '| f39 at', i, '| stub bytes', len(stub), '| stub == fi_cell.py:', same)
print('hunk A present:', 'k not in FI_KEYS' in cells[i], '| hunk B present:', 'FI_NOTE(mid, keys)' in cells[i])
print('markdown kept:', sum(1 for c in nb['cells'] if c['cell_type'] == 'markdown' and ''.join(c['source'])))
print('sha pin matches:', vals['FROZEN_SHA256'] == __import__('hashlib').sha256(base64.b64decode(vals['FROZEN_B64'])).hexdigest())
for k, s in enumerate(cells):
    if 'FI_NOTE' in s or 'mate_' in s:
        print('cell', k, 'signature:', s[:50].replace('\n', ' '))

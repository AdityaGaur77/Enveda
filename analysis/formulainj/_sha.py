import ast
import hashlib
import base64
import json
import re
import sys

for p in sys.argv[1:]:
    nb = json.load(open(p, encoding='utf8'))
    for c in nb['cells']:
        s = ''.join(c['source'])
        if re.search(r"FROZEN_B64\s*=\s*['\"]", s):
            vals = {}
            for node in ast.parse(s).body:
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                    if node.targets[0].id in ('FROZEN_B64', 'FROZEN_SHA256'):
                        vals[node.targets[0].id] = ast.literal_eval(node.value)
            raw = base64.b64decode(vals['FROZEN_B64'])
            print(p)
            print('  declared sha', vals.get('FROZEN_SHA256'))
            print('  actual   sha', hashlib.sha256(raw).hexdigest())
            print('  cells', len(json.loads(raw.decode('utf8'))['cells']))
            print('  last cells', [''.join(x['source'])[:60].replace('\n', ' ') for x in nb['cells'][-2:]])
            break

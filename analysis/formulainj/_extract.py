import ast, json, os, sys

CELL = 'analysis/formulainj/_cells/c26.py'
src = open(CELL, encoding='utf8').read()
tree = ast.parse(src)
out = 'analysis/formulainj/_frozen'
os.makedirs(out, exist_ok=True)
for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        name = node.targets[0].id
        try:
            v = ast.literal_eval(node.value)
        except Exception:
            continue
        if isinstance(v, str) and name.startswith('_RR8'):
            ext = 'py' if not name.endswith('Z') else 'b64'
            p = os.path.join(out, name.strip('_').lower() + '.' + ext)
            open(p, 'w', encoding='utf8').write(v)
            print(name, len(v), '->', p)

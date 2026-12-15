import ast, os
src = open('analysis/formulainj/_cells/c15.py', encoding='utf8').read()
tree = ast.parse(src)
out = 'analysis/formulainj/_frozen/mods'
os.makedirs(out, exist_ok=True)
for node in tree.body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) == 'MODULES':
        pass
# find MODULES['x'] = '...' statements
for node in tree.body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript):
        t = node.targets[0]
        key = ast.literal_eval(t.slice)
        v = ast.literal_eval(node.value)
        p = os.path.join(out, key)
        open(p, 'w', encoding='utf8').write(v)
        print(key, len(v))

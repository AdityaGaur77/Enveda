import ast
s = open('analysis/formulainj/_frozen/cells/f32.py', encoding='utf8').read()
t = ast.parse(s)
for n in ast.walk(t):
    if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == 'ENG_FILES':
        d = n.value
        for k, v in zip(d.keys, d.values):
            print(ast.literal_eval(k), len(ast.literal_eval(v)))

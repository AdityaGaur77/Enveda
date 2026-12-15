import json, pathlib, sys
for name in sys.argv[1:]:
    p = pathlib.Path(name)
    nb = json.loads(p.read_text(encoding='utf-8', errors='replace'))
    print('==', name, 'cells', len(nb.get('cells', [])))
    for i, c in enumerate(nb.get('cells', [])):
        src = ''.join(c.get('source', [])) if isinstance(c.get('source', []), list) else str(c.get('source',''))
        first = src.strip().splitlines()[0][:120] if src.strip() else '(empty)'
        print(i, c.get('cell_type'), len(src), first)

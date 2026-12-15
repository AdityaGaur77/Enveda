import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
for p in sys.argv[1:]:
    nb = json.loads(Path(p).read_text(encoding='utf-8'))
    print(p)
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] == 'code':
            outs = c.get('outputs') or []
            print(f'  c{i:02d} ec={c.get("execution_count")} outputs={len(outs)}')

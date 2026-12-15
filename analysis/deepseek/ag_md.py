import json, sys, glob, os
for p in sys.argv[1:]:
    nb = json.load(open(p, encoding='utf-8'))
    print('#' * 20, os.path.basename(p), 'cells', len(nb['cells']))
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] != 'markdown':
            continue
        src = ''.join(c['source']).strip()
        if not src:
            continue
        print(f'--- md cell {i} ---')
        print(src[:6000])

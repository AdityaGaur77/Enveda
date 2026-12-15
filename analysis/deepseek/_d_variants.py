import json, pathlib, re
for d in ['p524', 'p524sp', 'p524sn', 'p524st', 'p524s1', 'p524pop']:
    p = pathlib.Path('kaggle') / d
    ipys = sorted(p.glob('*.ipynb'))
    print('==', d, [x.name for x in ipys])
    if not ipys:
        continue
    nb = json.loads(ipys[0].read_text(encoding='utf-8', errors='replace'))
    print(' cells', len(nb['cells']))
    for i, c in enumerate(nb['cells']):
        src = ''.join(c.get('source', []))
        for key in ['STRAT_ON', 'STRAT_GROUP', 'STRAT_SNAPSHOT', 'lib_tau', 'AN2_TOP_SHARE', 'AN2_ON', 'AN2_MIN_PRED']:
            for line in src.splitlines():
                if key in line and '=' in line and 'def' not in line and len(line.strip()) < 160:
                    print(f'  c{i}:', line.strip()[:150])
                    break

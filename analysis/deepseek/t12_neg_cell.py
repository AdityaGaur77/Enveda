import json, sys

path = sys.argv[1]
idx = [int(x) for x in sys.argv[2].split(',')]
nb = json.load(open(path, encoding='utf-8'))
cs = nb['cells']
for i in idx:
    print(f'===== CELL {i} =====')
    print(''.join(cs[i]['source']))

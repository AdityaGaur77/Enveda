import json, sys
p = sys.argv[1]
idx = int(sys.argv[2])
nb = json.load(open(p, encoding='utf-8'))
src = ''.join(nb['cells'][idx]['source'])
print(src)

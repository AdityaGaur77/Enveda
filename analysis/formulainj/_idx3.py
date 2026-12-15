import json, sys, os
for p in sys.argv[1:]:
    nb = json.load(open(p, encoding='utf8'))
    print('===', p, 'cells', len(nb['cells']))
    for i, c in enumerate(nb['cells']):
        s = ''.join(c['source'])
        print('%02d %-3s %7d  %s' % (i, c['cell_type'], len(s), s.split('\n')[0][:90]))

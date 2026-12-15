import json, glob, os
for p in sorted(glob.glob('research/r1211/r6/der2*.json')):
    print('==', p)
    d = json.load(open(p))
    print({k: d[k] for k in d if k in ('tau', 'lists', 'lists_with_nbr', 'r1_right_after', 'r2_right_after', 'n1c_moved', 'n1c_top1_changed', 'n1c_gain_units')})
    for k in ('DER-1', 'SIM-T', 'UNION'):
        if k in d: print(' ', k, d[k])

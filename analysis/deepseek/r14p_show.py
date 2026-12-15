import json, os
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
d = json.load(open(os.path.join(W, 'r14p_final.json')))
for k in ('price', 'split', 'controls', 'perm'):
    print('###', k)
    print(json.dumps(d[k], indent=1))
print('### fires (counts + detail)')
for bn, fs in d['fires'].items():
    print(bn, len(fs), fs)

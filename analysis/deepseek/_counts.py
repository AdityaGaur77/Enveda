import json, sys, io, collections
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
d = json.load(open(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\fusion_struct.json'))
print('notebooks', len(d))
print('frozen hash counts:', dict(collections.Counter(r['frozen'] for r in d)))
same = [r for r in d if r['frozen'] == '6b2d1bd66ab5']
print('same-bundle', len(same))
# stage signature counts
sig = collections.Counter(tuple(sorted(r['stage'])) for r in same)
for s, n in sig.most_common():
    print(n, s)

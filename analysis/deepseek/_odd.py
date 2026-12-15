import json, os, re, base64, hashlib, sys, io, collections
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
R = r'C:\Users\adity\Downloads\Enveda'
struct = json.load(open(os.path.join(R, 'analysis', 'deepseek', 'fusion_struct.json')))
odd = [r for r in struct if r['frozen'] in ('7efe3b1833df', '04768728273c')]
print(json.dumps(odd, indent=1)[:1500])
print()
# list the 71 same-bundle notebooks, grouped by their stage signature
same = [r for r in struct if r['frozen'] == '6b2d1bd66ab5']
print('same-bundle notebooks:', len(same))
keys = sorted(set(k for r in same for k in r['stage']))
print('stage keys seen:', keys)
sig = collections.Counter(tuple(sorted(r['stage'])) for r in same)
for s, n in sig.most_common():
    print(n, s)

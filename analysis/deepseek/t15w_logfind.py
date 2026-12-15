import os
base = r'C:\Users\adity\Downloads\Enveda'
out = []
for dp, dn, fn in os.walk(base):
    if '.git' in dp or 'node_modules' in dp:
        continue
    for f in fn:
        if f.endswith('.log') and 'p531' in f.lower():
            p = os.path.join(dp, f)
            out.append((os.path.getsize(p), p))
out.sort(reverse=True)
for s, p in out[:40]:
    print(s, p)
print(len(out))

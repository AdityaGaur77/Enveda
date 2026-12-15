import os, csv, glob
roots = [r'C:\Users\adity\Downloads\Enveda\work', r'C:\Users\adity\Downloads\Enveda\analysis', r'C:\Users\adity\Downloads\Enveda\research']
hits = []
for root in roots:
    for dp, dn, fn in os.walk(root):
        if '.git' in dp:
            continue
        for f in fn:
            if not f.lower().endswith('.csv'):
                continue
            p = os.path.join(dp, f)
            try:
                if os.path.getsize(p) > 40_000_000:
                    continue
                with open(p, 'r', encoding='utf-8', errors='replace') as fh:
                    hdr = fh.readline()
                    n = 0
                    for _ in fh:
                        n += 1
            except Exception:
                continue
            if 'molecule_id' in hdr.lower() and 'smiles' in hdr.lower() and n in (400, 12, 399, 401):
                hits.append((n, p, hdr.strip()[:80]))
for h in sorted(hits):
    print(h[0], h[1], '|', h[2])
print(len(hits))

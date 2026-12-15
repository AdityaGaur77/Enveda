import os, re, json
pat = re.compile(r"\[ice\s+([\d.]+)s\] chunk: (\d+) mols (\d+) jobs ([\d.]+)s")
patg = re.compile(r"\[gl\s+([\d.]+)s\] chunk: (\d+) mols (\d+) jobs ([\d.]+)s")
rows = []
for dp, dn, fn in os.walk('work'):
    for f in fn:
        if not (f.endswith('.log') or f.endswith('.err') or f.endswith('.json') or f.endswith('.txt')):
            continue
        p = os.path.join(dp, f)
        try:
            if os.path.getsize(p) > 60_000_000:
                continue
            txt = open(p, encoding='utf8', errors='replace').read()
        except Exception:
            continue
        for m in pat.finditer(txt):
            t, nm, nj, dt = float(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))
            rows.append(('ice', p, t, nm, nj, dt, nj / dt if dt else 0))
        for m in patg.finditer(txt):
            t, nm, nj, dt = float(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))
            rows.append(('gl', p, t, nm, nj, dt, nj / dt if dt else 0))
seen = set()
for r in rows:
    key = (r[0], r[1], r[3], r[4], r[5])
    if key in seen:
        continue
    seen.add(key)
    print(f'{r[0]} {r[1]}  start={r[2]}  mols={r[3]} jobs={r[4]} dt={r[5]} rate={r[6]:.1f}/s  jobs/mol={r[4]/r[3]:.1f}')
print('unique rows', len(seen))

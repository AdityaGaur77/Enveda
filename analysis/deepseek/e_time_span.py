import glob, re, os
rows = []
for f in glob.glob('work/**/*.log', recursive=True) + glob.glob('work/klogs/**/*.log', recursive=True):
    try:
        txt = open(f, encoding='utf-8', errors='ignore').read()
    except Exception:
        continue
    ts = [float(x) for x in re.findall(r'"time"\s*:\s*([0-9]+\.?[0-9]*)', txt)]
    if len(ts) > 20:
        rows.append((max(ts), os.path.basename(f), len(ts)))
for t, f, n in sorted(rows, reverse=True)[:25]:
    print('%8.0fs (%5.2fh)  %-45s lines=%d' % (t, t/3600, f, n))

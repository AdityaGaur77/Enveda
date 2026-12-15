import glob, json, os, re
for f in glob.glob('work/klogs/**/*.log', recursive=True) + glob.glob('work/**/*.log', recursive=True) + \
         glob.glob('kaggle/**/*.log', recursive=True):
    try:
        lines = open(f, encoding='utf-8', errors='ignore').read().splitlines()
    except Exception:
        continue
    hits = []
    for ln in lines:
        if ('ICE+GL finished' in ln or 'ICE+GL rerank_multi complete' in ln or 'icegl2]' in ln or
            'ICE meta' in ln or 'GL meta' in ln or 'execution receipt' in ln.lower()):
            m = re.search(r'"time"\s*:\s*([0-9.]+)', ln)
            t = float(m.group(1)) if m else -1
            payload = ln[ln.find('"data"'):][:190] if '"data"' in ln else ln[:190]
            hits.append((t, payload))
    if not hits:
        continue
    full = any('"is_full_run": true' in ln for ln in lines)
    print('\nFILE', f, '| full_run', full, '| hits', len(hits))
    for t, p in hits[:12]:
        print('  t=%9.1fs (%.2fh)' % (t, t/3600), p)

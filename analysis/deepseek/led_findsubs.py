import os, glob, pandas as pd, numpy as np
hits = []
for p in glob.glob('work/**/submission*.csv', recursive=True) + glob.glob('work/*/submission*.csv') + glob.glob('kaggle/**/submission*.csv', recursive=True) + glob.glob('analysis/**/submission*.csv', recursive=True):
    try:
        if os.path.getsize(p) < 20000:
            continue
        d = pd.read_csv(p, dtype=str, keep_default_na=False)
        if 'molecule_id' not in d or 'smiles' not in d:
            continue
        n = d.smiles.map(lambda s: len([x for x in s.split(';') if x]))
        hits.append((p, len(d), float(np.median(n)), int(n.max()), int((n >= 10).sum())))
    except Exception:
        pass
seen = set()
for h in sorted(hits, key=lambda x: -x[4])[:50]:
    if h[0] in seen: continue
    seen.add(h[0])
    print(h)

"""How many candidate rows do the p531s upstream stages actually produce?

Idea 3 (26-40 rescue) is only implementable if a stage upstream of the fusion
carries more than 25 candidates per molecule.  Scan every artefact that looks
like a candidate list the pipeline writes.
"""
import glob
import os
import re
from collections import Counter

import pandas as pd

PATS = [
    'analysis/**/submission_V2.csv',
    'analysis/**/submission_CUSTOM.csv',
    'analysis/**/submission_pre_e160.csv',
    'analysis/**/submission_before_agree.csv',
    'analysis/**/submission_pre_overlay.csv',
    'analysis/**/submission_before_vt.csv',
    'analysis/**/submission_pre_c2probe.csv',
    'analysis/**/c2_real_dryrun.csv',
]
seen = set()
for pat in PATS:
    for p in sorted(glob.glob(pat, recursive=True)):
        if p in seen or not os.path.isfile(p):
            continue
        seen.add(p)
        try:
            d = pd.read_csv(p, dtype=str, keep_default_na=False)
        except Exception as e:
            print(p, 'ERR', repr(e)[:80])
            continue
        col = 'smiles' if 'smiles' in d.columns else (d.columns[1] if len(d.columns) > 1 else None)
        if col is None:
            continue
        cnt = Counter()
        for x in d[col]:
            raw = (x or '').strip()
            if not raw:
                continue
            sep = ';' if ';' in raw else (' ' if ' ' in raw else None)
            if sep is None:
                cnt[1] += 1
            else:
                cnt[len([s for s in raw.split(sep) if s.strip()])] += 1
        if not cnt:
            continue
        print(f'{p}\n   rows={sum(cnt.values())} max={max(cnt)} hist={dict(sorted(cnt.items())[:8])}')
print('--- scanned', len(seen), 'files')

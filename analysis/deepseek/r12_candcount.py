"""How many candidate rows does the pipeline carry per molecule at cell_37's input?

Idea 3 (26-40 rescue) is only meaningful if the list that reaches cell_37 has more
than 25 rows.  Check every locally available submission artefact.
"""
import csv
import glob
import os
from collections import Counter

CANDS = [
    'analysis/deepseek/p524_kaggle_out/submission.csv',
    'analysis/uniqpost/runs/commit/submission.csv',
    'analysis/selfcal/work/npl05c_live/submission.csv',
    'analysis/probes/work/run_vt_rerun_novt/submission.csv',
]
for pat in ('analysis/**/submission.csv',):
    for p in sorted(glob.glob(pat, recursive=True))[:200]:
        if p not in CANDS:
            CANDS.append(p)

out = {}
for p in CANDS:
    if not os.path.isfile(p):
        continue
    try:
        with open(p, newline='', encoding='utf-8') as fh:
            rd = csv.DictReader(fh)
            if not rd.fieldnames:
                continue
            col = 'smiles' if 'smiles' in rd.fieldnames else ('predicted_smiles' if 'predicted_smiles' in rd.fieldnames else None)
            if col is None:
                continue
            cnt = Counter()
            nonempty = 0
            for row in rd:
                raw = (row.get(col) or '').strip()
                if not raw:
                    continue
                nonempty += 1
                sep = ';' if ';' in raw else ' '
                n = len([s for s in raw.split(sep) if s.strip()])
                cnt[n] += 1
            if not nonempty:
                continue
            out[p] = {'rows': nonempty, 'len_hist': dict(sorted(cnt.items())[:12]),
                      'max': max(cnt), 'n_ge26': sum(v for k, v in cnt.items() if k >= 26)}
    except Exception as e:
        out[p] = {'error': repr(e)}

for p, d in sorted(out.items()):
    print(p, d)

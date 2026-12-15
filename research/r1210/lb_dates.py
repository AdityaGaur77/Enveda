# Pull the public LB with submission dates; test whether equal displayed scores are ordered by date (=> rounded ranking).
import subprocess, csv, io, json, sys, re
rows, tok = [], None
for p in range(int(sys.argv[1]) if len(sys.argv) > 1 else 80):
    cmd = ['kaggle', 'competitions', 'leaderboard', 'enveda-CASMI26-molecule-id-mass-spectra', '--show', '--csv']
    if tok: cmd += ['--page-token', tok]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding='utf8').stdout
    m = re.search(r'Next Page Token = (\S+)', out); tok = m.group(1) if m else None
    body = '\n'.join(l for l in out.splitlines() if not l.startswith(('Next Page', 'Warning')))
    rows += list(csv.DictReader(io.StringIO(body)))
    if not tok: break
json.dump(rows, open('research/r1210/lb_dates.json', 'w'))
from itertools import groupby
bad = tot = 0
for s, g in groupby(rows, key=lambda r: r['score']):
    g = list(g); d = [r['submissionDate'] for r in g]
    if len(g) > 1:
        tot += 1; inv = sum(a > b for a, b in zip(d, d[1:]))
        if inv: bad += 1
        print(s, 'n', len(g), 'date inversions', inv)
print('rows', len(rows), 'groups>1', tot, 'groups with inversions', bad)

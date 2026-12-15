"""Reconcile the 5a fixed/broken counts: 5a counts against the *pop* base ranker, not against the kz rule.

Checks both conventions on ALL / TRAIN / CLEAN / NOT_TRAIN so the report can quote 5a's numbers and the
kz-relative ones side by side.
"""
import json
import sys
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
OUT = ROOT / 'analysis/deepseek/work/lamleak'
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

REG = [
    ('kz        [0.5, 0.5]', (0.5, 0.5)),
    ('GL-heavy  [0.65, 0.65]', (0.65, 0.65)),
    ('GL-heavy  [0.5, 0.85]', (0.5, 0.85)),
    ('GL-heavy  [0.5, 1.0]', (0.5, 1.0)),
    ('GL-heavy  [0.5, 1.25]', (0.5, 1.25)),
    ('GL-heavy  [0.5, 1.5]', (0.5, 1.5)),
    ('ICE-heavy [0.35, 0.65]', (0.35, 0.65)),
]


def main():
    mols = json.loads((OUT / 'bench.json').read_text(encoding='utf-8'))
    for m in mols:
        n = len(m['smis'])
        b = [1.0 / (i + 1) for i in range(n)]
        cols = [m['sc']['metfrag'], m['sc']['glacier']]
        m['top'] = {}
        for name, lam in REG:
            order = gl_fuse.rerank_multi(m['smis'], None, b, m['fms'], cols, list(lam), top_n=n, min_covered=2)
            m['top'][name] = (order[0] == m['truth'])

    S = {
        'ALL': mols,
        'NOT_TRAIN': [m for m in mols if not m['truth_in_msg_train']],
        'CLEAN': [m for m in mols if not m['truth_in_msg']],
        'TRAIN': [m for m in mols if m['truth_in_msg_train']],
    }
    base = REG[0][0]
    print(f'{"subset":10s} {"lambda":24s} {"vs POP base":>14s} {"vs KZ rule":>14s}')
    res = {}
    for sname, rows in S.items():
        for name, _ in REG:
            up_pop = sum(1 for m in rows if m['top'][name] and m['truth'] != 0)
            dn_pop = sum(1 for m in rows if not m['top'][name] and m['truth'] == 0)
            up_kz = sum(1 for m in rows if m['top'][name] and not m['top'][base])
            dn_kz = sum(1 for m in rows if not m['top'][name] and m['top'][base])
            res[f'{sname}|{name}'] = dict(up_pop=up_pop, dn_pop=dn_pop, up_kz=up_kz, dn_kz=dn_kz)
            print(f'{sname:10s} {name:24s} {up_pop:+6d}/{dn_pop:<6d} {up_kz:+6d}/{dn_kz:<6d}')
        print()
    (OUT / 'reconcile.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

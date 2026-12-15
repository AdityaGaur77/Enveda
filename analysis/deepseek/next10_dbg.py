"""Debug the agree-gate arm: how many molecules change, and does blocking really happen."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402
sys.path.insert(0, str(ROOT / 'analysis/deepseek'))
import next10_bench2 as B  # noqa: E402


def main():
    mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
    rows = [m for m in mols if not m['truth_in_msg']]
    diff = 0
    blocked_groups = 0
    unblocked_groups = 0
    for m in rows:
        o = list(range(len(m['smis'])))
        a = B.fuse_on(m, o, (0.5, 0.5))
        b = B.fuse_on(m, o, (0.5, 0.5), agree=True)
        diff += int(a != b)
        fms = m['fms'][:25]
        g = {}
        for i, f in enumerate(fms):
            g.setdefault(f, []).append(i)
        for f, idx in g.items():
            if len(idx) < 2:
                continue
            vi = [m['sc']['metfrag'].get(m['smis'][i]) for i in idx]
            vg = [m['sc']['glacier'].get(m['smis'][i]) for i in idx]
            ai = [idx[j] for j, v in enumerate(vi) if v is not None]
            ag = [idx[j] for j, v in enumerate(vg) if v is not None]
            ok = bool(ai) and bool(ag) and \
                max(ai, key=lambda i: m['sc']['metfrag'][m['smis'][i]]) == \
                max(ag, key=lambda i: m['sc']['glacier'][m['smis'][i]])
            if ok:
                unblocked_groups += 1
            else:
                blocked_groups += 1
    print('molecules where agree-gate differs from kz:', diff, '/', len(rows))
    print('groups: allowed', unblocked_groups, 'blocked', blocked_groups)


if __name__ == '__main__':
    main()

"""Step through agree-gate on molecules whose group is allowed, and on false (should differ from kz)."""
import json
import sys
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402


def allowed(m):
    g = {}
    for i, f in enumerate(m['fms'][:25]):
        g.setdefault(f, []).append(i)
    res = []
    for f, idx in g.items():
        if len(idx) < 2:
            continue
        ice, gl = m['sc']['metfrag'], m['sc']['glacier']
        ai = [i for i in idx if ice.get(m['smis'][i]) is not None]
        ag = [i for i in idx if gl.get(m['smis'][i]) is not None]
        ok = bool(ai) and bool(ag) and max(ai, key=lambda i: ice[m['smis'][i]]) == \
            max(ag, key=lambda i: gl[m['smis'][i]])
        res.append((ok, len(idx)))
    return res


def main():
    mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
    rows = [m for m in mols if not m['truth_in_msg']]
    n_ok = 0
    for m in rows:
        al = allowed(m)
        if not any(a[0] for a in al):
            continue
        n_ok += 1
        smis = m['smis']
        b = [1.0 / (i + 1) for i in range(len(smis))]
        no_block = gl_fuse.rerank_multi(smis, None, b, m['fms'][:25], [m['sc']['metfrag'], m['sc']['glacier']],
                                       [0.5, 0.5], top_n=25, min_covered=2)
        if n_ok <= 5:
            print(m['mid'], 'groups', al)
            print('  knee   ', no_block[:8])
            print('  identity', list(range(8)))
        if n_ok == 8:
            break
    print('molecules with an allowed group:', sum(1 for m in rows if any(a[0] for a in allowed(m))))


if __name__ == '__main__':
    main()

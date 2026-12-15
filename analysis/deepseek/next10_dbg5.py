"""Do the [0.5,0.85] moves live entirely inside argmax-agree groups?"""
import json
import sys
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402


def gate(m, lam):
    frac = {}
    for i, f in enumerate(m['fms'][:25]):
        frac.setdefault(f, []).append(i)
    return frac


def fused(m, lam, blocked=None):
    b = [1.0 / (i + 1) for i in range(len(m['smis']))]
    fms = list(m['fms'][:25])
    if blocked:
        fms = [f + '\x00b' if f in blocked else f for f in fms]
    return gl_fuse.rerank_multi(m['smis'], None, b, fms, [m['sc']['metfrag'], m['sc']['glacier']],
                                list(lam), top_n=25, min_covered=2)


def main():
    mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
    rows = [m for m in mols if not m['truth_in_msg']]
    for lam in ((0.5, 0.5), (0.5, 0.85), (0.5, 1.0), (0.5, 1.25)):
        diff = 0
        for m in rows:
            ice, gl = m['sc']['metfrag'], m['sc']['glacier']
            blocked = set()
            for f, idx in gate(m, lam).items():
                if len(idx) < 2:
                    continue
                ai = [i for i in idx if ice.get(m['smis'][i]) is not None]
                ag = [i for i in idx if gl.get(m['smis'][i]) is not None]
                ok = bool(ai) and bool(ag) and max(ai, key=lambda i: ice[m['smis'][i]]) == \
                    max(ag, key=lambda i: gl[m['smis'][i]])
                if not ok:
                    blocked.add(f)
            if fused(m, lam) != fused(m, lam, blocked):
                diff += 1
        print(f'lams {lam}: molecules where agree-gate changes the fused order: {diff}/{len(rows)}')


if __name__ == '__main__':
    main()

"""Sanity: does the block-suffix trick work, and do blocked groups move at all?"""
import json
import sys
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
rows = [m for m in mols if not m['truth_in_msg']]


def run(m, lam, block_all=False):
    b = [1.0 / (i + 1) for i in range(len(m['smis']))]
    fms = list(m['fms'][:25])
    if block_all:
        fms = [f + '\x00b' for f in fms]
    return gl_fuse.rerank_multi(m['smis'], None, b, fms, [m['sc']['metfrag'], m['sc']['glacier']],
                                list(lam), top_n=25, min_covered=2)


n_ident = sum(1 for m in rows if run(m, (0.5, 1.25), block_all=True) == list(range(len(m['smis']))))
print('block_all == identity for', n_ident, '/', len(rows))

# molecules with a single group of 25 and argmax disagreement
cnt = 0
for m in rows:
    ice, gl = m['sc']['metfrag'], m['sc']['glacier']
    fms = m['fms'][:25]
    if len(set(fms)) != 1:
        continue
    idx = list(range(25))
    ai = [i for i in idx if ice.get(m['smis'][i]) is not None]
    ag = [i for i in idx if gl.get(m['smis'][i]) is not None]
    ok = bool(ai) and bool(ag) and max(ai, key=lambda i: ice[m['smis'][i]]) == max(ag, key=lambda i: gl[m['smis'][i]])
    if ok:
        continue
    cnt += 1
    if cnt <= 6:
        moved = run(m, (0.5, 1.25)) != idx
        print(m['mid'], 'single-group, disagree -> moved at 1.25:', moved, run(m, (0.5, 1.25))[:6])
print('single-group disagree molecules:', cnt)

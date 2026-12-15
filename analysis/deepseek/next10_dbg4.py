"""Trace fuse_on(agree=True) on one molecule to find why it equals kz."""
import json
import sys
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
m = next(x for x in mols if x['mid'] == 'gnps:FRIZVHMAECRUBR')
order = list(range(len(m['smis'])))
smis2 = [m['smis'][i] for i in order]
fms2 = [m['fms'][i] for i in order]
ice, gl = m['sc']['metfrag'], m['sc']['glacier']
groups = {}
for i in range(min(25, len(order))):
    groups.setdefault(fms2[i], []).append(i)
print('n groups', {k: len(v) for k, v in groups.items()})
block = set()
for f, idx in groups.items():
    if len(idx) < 2:
        continue
    vi = [ice.get(smis2[i]) for i in idx]
    vg = [gl.get(smis2[i]) for i in idx]
    ai = [idx[j] for j, v in enumerate(vi) if v is not None]
    ag = [idx[j] for j, v in enumerate(vg) if v is not None]
    ok = bool(ai) and bool(ag) and max(ai, key=lambda i: ice[smis2[i]]) == max(ag, key=lambda i: gl[smis2[i]])
    print('group', f, 'size', len(idx), 'ok', ok,
          'ice argmax', max(ai, key=lambda i: ice[smis2[i]]) if ai else None,
          'gl argmax', max(ag, key=lambda i: gl[smis2[i]]) if ag else None)
    if not ok:
        block.add(f)
print('blocked', block)
f2 = [f + '\x00blocked' if f in block else f for f in fms2]
b = [1.0 / (i + 1) for i in range(len(order))]
o2 = gl_fuse.rerank_multi(smis2, None, b, f2, [ice, gl], [0.5, 0.5], top_n=25, min_covered=2)
print('gated order', o2[:8])
o3 = gl_fuse.rerank_multi(smis2, None, b, fms2, [ice, gl], [0.5, 0.5], top_n=25, min_covered=2)
print('kz order   ', o3[:8])

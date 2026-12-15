"""Demonstrate the stale-nfp bug in vt_core.neural_rerank after the vt2 rewrite."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'analysis/deepseek/work/vt2_review'))
import importlib.util
spec = importlib.util.spec_from_file_location('vc', ROOT / 'analysis/deepseek/work/vt2_review/vt_core.py')
vc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vc)

# Case A: one-step record had 20 candidates (thin window), vt2 rewrote it to 50.
d = dict(smiles=['old%d' % i for i in range(20)] + ['new%d' % i for i in range(30)],
         s=list(np.linspace(2, 1, 50)), keys=[], fz=[], prior=[], pc=[], nb=[])
scores = [np.random.default_rng(0).normal(size=20)]
try:
    vc.neural_rerank(d, scores, [0.65], 40)
    print('case A (20 -> 50): no error (unexpected)')
except Exception as e:
    print('case A (20 -> 50):', type(e).__name__, str(e)[:90])

# Case B: 50 -> 50 (no length error) but scores belong to the OLD first 40.
d = dict(smiles=['c%d' % i for i in range(50)], s=list(np.linspace(2, 1, 50)),
         keys=[], fz=[], prior=[], pc=[], nb=[])
scores = [np.zeros(40)]
vc.neural_rerank(d, scores, [0.65], 40)
print('case B (50 -> 50): top-1 after rerank =', d['smiles'][0], '(tie, stable)')
scores = [np.arange(40, dtype=float)]   # monotonically increasing: score row i belongs to old c_i
d = dict(smiles=['c%d' % i for i in range(50)], s=list(np.linspace(2, 1, 50)),
         keys=[], fz=[], prior=[], pc=[], nb=[])
vc.neural_rerank(d, scores, [0.65], 40)
print('case B (50 -> 50): top-5 after rerank =', d['smiles'][:5], '| first-5 s =', [round(x, 3) for x in d['s'][:5]])

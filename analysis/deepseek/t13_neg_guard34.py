import sys
from pathlib import Path
import numpy as np
R = Path(r'C:/Users/adity/Downloads/Enveda')
sys.path.insert(0, str(R / 'analysis/deepseek'))
import n1_leakfree as n
import t13_neg_price as tp
import t13_neg_final as tf

c41 = n.load_c41()
Qs, _ = n.load_lists(c41, 'san'); n.prepare_votes(Qs, c41)
Qp, _ = n.load_lists(c41, 'nnpop'); n.prepare_votes(Qp, c41)
for tag, Q in (('san', Qs), ('nnpop', Qp)):
    d = {x['qk']: x for x in Q}
    picks = {q: r for q in tp.NEG if (r := tp.analyse(d[q], votes_min=3, ranks=range(1, 5))[0])}
    v = tf.price_set(Q, picks, tp.NEG, np.random.default_rng(1313))
    print(tag, {k: v[k] for k in ('fires', 'fix', 'hurt', 'units', 'h0', 'h1', 'jit_p95', 'p_ge')})
    print('  ', v['rows'])

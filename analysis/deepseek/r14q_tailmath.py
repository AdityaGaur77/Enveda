import numpy as np
from scipy.optimize import brentq

N = 400
q_weak = 270 / 400
s_strong = 1 - q_weak
MRR = 0.531
RANKS = np.arange(2, 26)

def pr_zipf(alpha, ranks=RANKS):
    p = ranks ** (-alpha)
    return p / p.sum()

def alpha_for(target_mean_inv, ranks=RANKS):
    # target = sum p_r / r  (un-normalised share of score from strong lists)
    tgt = target_mean_inv / len(ranks) if False else target_mean_inv
    # we want sum_r p_r/r = tgt  where sum p_r = 1 (conditional on strong)
    f = lambda a: float((pr_zipf(a) / ranks).sum() - tgt / s_strong)
    lo, hi = -8.0, 20.0
    return brentq(f, lo, hi)

for f1 in [0.3685, 0.40, 0.44, 0.48, 0.518]:
    target = MRR - f1           # sum_r p_r/r over all 400
    a = alpha_for(target)
    p = pr_zipf(a)
    mean_inv_r = float((p / RANKS).sum())
    mean_r = float((p * RANKS).sum())
    e_inv_r2 = float((p / RANKS**2).sum())
    demote_all = s_strong * float((p * (1/RANKS - 1/(RANKS+1))).sum())
    print('f1=%.4f alpha=%6.3f mean_r=%5.2f mean1/r=%.3f E1/r2=%.4f  cost_all_demote=%.4f' % (
        f1, a, mean_r, mean_inv_r, e_inv_r2, demote_all))
    for slots in [(2,4,6), (23,24,25), (2,), (23,)]:
        cost = 0.0
        for k in slots:
            # truth at r>=k shifts to r+1 ; r=25 falls off
            m = RANKS >= k
            d = (1/(RANKS[m]+1) - 1/RANKS[m])
            d = np.where(RANKS[m] == 25, -1/25, d)
            cost += s_strong * float((p[m] * d).sum())
        print('    slots %s -> per-list cost %.5f ; per 400 lists %.4f' % (str(slots), cost, cost*400))

import numpy as np
from scipy.optimize import brentq

R = np.arange(2, 26).astype(float)
S = 0.531
DP = -0.013

def pzip(a):
    w = R ** (-a); return w / w.sum()

def disp(p, slots):
    c = 0.0
    for s in slots:
        m = R >= s
        d = 1.0 / (R[m] + 1) - 1.0 / R[m]
        d = np.where(R[m] == 25, -1.0 / 25, d)
        c += float((p[m] * d).sum())
    return c

def solve(f1):
    E1 = lambda a: float((pzip(a) / R).sum())
    Cd = lambda a: disp(pzip(a), (2, 4, 6))
    g = lambda a: E1(a) / Cd(a) - (S - f1) / (-DP)
    a = brentq(g, -6, 12)
    p = pzip(a)
    mass = (S - f1) / E1(a)
    z0 = 1 - f1 - mass
    return a, z0, mass, p

print('f1  alpha  absent  mass  meanr  dpt_cost  p(r>=23)')
for f1 in [0.30, 0.33, 0.35, 0.367, 0.38, 0.40, 0.42, 0.44, 0.46]:
    try:
        a, z0, mass, p = solve(f1)
    except Exception as e:
        print('%.3f  fail %s' % (f1, e)); continue
    dpt = mass * disp(p, (23, 24, 25))
    deepp = float(p[R >= 23].sum())
    print('%.3f %6.2f %6.3f %5.3f %5.2f %9.5f %8.4f' % (f1, a, z0, mass, float((p*R).sum()), dpt, deepp))

import numpy as np
from scipy.optimize import brentq

R = np.arange(2, 26).astype(float)
S = 0.531
DP = -0.013
G = 106.0 / 655.0   # an_swap: strong (lib_max>=0.825) = 106/655


def pzip(a):
    w = R ** (-a)
    return w / w.sum()


def disp(p, slots):
    c = 0.0
    for s in slots:
        m = R >= s
        d = 1.0 / (R[m] + 1) - 1.0 / R[m]
        d = np.where(R[m] == 25, -1.0 / 25, d)
        c += float((p[m] * d).sum())
    return c


def solve(g):
    f = lambda a: g * disp(pzip(a), (2, 4, 6)) - DP
    a = brentq(f, -2, 6)
    p = pzip(a)
    return a, p


for g in [0.12, 0.162, 0.20, 0.25, 0.30]:
    try:
        a, p = solve(g)
    except Exception as e:
        print('g=%.3f fail %s' % (g, e)); continue
    E1 = float((p / R).sum())
    f1 = S - g * E1
    dpt = g * disp(p, (23, 24, 25))
    pd = float(p[R >= 23].sum())
    p_deep = G if False else g * pd
    print('g=%.3f a=%5.2f f1=%.3f absent=%.3f E1=%.3f dpt=%.5f p(r>=23)=%.4f p_deep(priv)=%.4f meanr=%.1f p2=%.3f' % (
        g, a, f1, 1 - f1 - g, E1, dpt, pd, p_deep, float((p * R).sum()), p[0]))

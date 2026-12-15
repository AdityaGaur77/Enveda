import numpy as np
from scipy.optimize import brentq, fsolve
R = np.arange(2, 26).astype(float)

def pzip(alpha):
    w = R ** (-alpha)
    return w / w.sum()

def disp_cost(p, slots):
    c = 0.0
    for s in slots:
        m = R >= s
        d = 1.0 / (R[m] + 1) - 1.0 / R[m]
        d = np.where(R[m] == 25, -1.0 / 25, d)
        c += float((p[m] * d).sum())
    return c

def system(x, a=0.08, target=0.531, dp=-0.013, slots=(2, 4, 6)):
    f1, alpha = x
    p = pzip(alpha)
    mass = 1 - f1 - a
    s = f1 + mass * float((p / R).sum())
    c = mass * disp_cost(p, slots)
    return [s - target, c - dp]

for a in [0.05, 0.08, 0.10, 0.15]:
    for guess in [(0.40, 3.0), (0.45, 5.0), (0.35, 2.0)]:
        try:
            sol, info, ier, msg = fsolve(system, guess, args=(a,), full_output=True)
            if ier == 1:
                f1, al = sol
                p = pzip(al)
                mass = 1 - f1 - a
                print('a=%.2f f1=%.3f alpha=%.2f mass=%.3f meanrank=%.2f dpt=%.5f' % (
                    a, f1, al, mass, float((p*R).sum()), mass*disp_cost(p, (23, 24, 25))))
        except Exception as e:
            pass

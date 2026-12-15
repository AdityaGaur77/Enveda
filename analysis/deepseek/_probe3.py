import sys
sys.path.insert(0, 'analysis/deepseek')
import numpy as np
import r14_pick as R

c = R.calibrate()
n1 = 333
delta = 0.526 - 0.531
W, L, post = R.posterior_grid("coin", n1, delta)
kp = [(k, R.hyper_pmf(k, R.N, n1, R.NPRIV)) for k in range(0, min(n1, R.NPRIV) + 1)]
kp = [(k, p) for k, p in kp if p > 1e-12]
idx = np.argsort(post.ravel())[::-1][:225]
Wf = W.ravel()[idx]
Lf = L.ravel()[idx]
Pf = post.ravel()[idx]
Pf = Pf / Pf.sum()
pw_ = 0.0
pmean = 0.0
psd = 0.0
for w, l, pw in zip(Wf, Lf, Pf):
    for k, pk in kp:
        d = R.net_pmf(k, float(w), float(l))
        nets = np.arange(-k, k + 1)
        tow = pw * pk
        pw_ += tow * d[nets > 0].sum()
        pmean += tow * float((d * nets).sum())
        psd += tow * float((d * nets ** 2).sum())
print("P(net>0)", pw_, "mean net", pmean, "sd net", (psd - pmean ** 2) ** .5)

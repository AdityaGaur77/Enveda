import sys
sys.path.insert(0, 'analysis/deepseek')
import numpy as np
import r14_pick as R

c = R.calibrate()
n1 = 333
delta = 0.526 - 0.531
W, L, post = R.posterior_grid("coin", n1, delta)
print("posterior mean w,l", float((W * post).sum()), float((L * post).sum()))
kp = [(k, R.hyper_pmf(k, R.N, n1, R.NPRIV)) for k in range(0, min(n1, R.NPRIV) + 1)]
kp = [(k, p) for k, p in kp if p > 1e-12]
print("kpriv mean", sum(k * p for k, p in kp), "n terms", len(kp))

import numpy as np
R = np.arange(2, 26).astype(float)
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
for a in [-6,-4,-2,0,0.5,1,2,3,4,6,8,12]:
    p=pzip(a); E=float((p/R).sum()); C=disp(p,(2,4,6)); D=disp(p,(23,24,25))
    print('a=%5.1f E1=%.4f Cd=%.5f E1/Cd=%8.2f D=%.6f ratioCd/D=%8.1f meanr=%.2f'%(a,E,C,E/C,D,C/D if D else 0,float((p*R).sum())))
print('need ratio', (0.531-0.40)/0.013)

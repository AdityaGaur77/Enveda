"""Panel check of PubChem vendor/catalogue flags as a prior on top of FPNet A+D and popularity."""
import numpy as np
import pandas as pd

P = r'C:/Users/adity/Downloads/Enveda/ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/'
V = r'C:/Users/adity/Downloads/Enveda/ext/pubchem_sources/'
pop = np.load(P + 'pool_lsid.npy').astype(float) + np.load(P + 'pool_lpmid.npy').astype(float)
vf = np.load(V + 'pool_vflags.npy').astype(int)
nv = np.log1p(np.load(V + 'pool_nvend.npy').astype(float))
df = pd.read_parquet('panel/panel_A.parquet'); df = df[df.truth_in].reset_index(drop=True)
FA = {r.sid: np.load(f'panel/fz_A_{r.sid}.npy').astype(float) for r in df.itertuples()}
FD = {r.sid: np.load(f'panel/fz_D_{r.sid}.npy').astype(float) for r in df.itertuples()}
z = lambda x: (x - x.mean()) / (x.std() + 1e-9)


def ev(fn, sel=None):
    rr = []
    for r in df.itertuples():
        if sel is not None and not sel(r):
            continue
        c = np.arange(r.cand_a, r.cand_b); s = fn(r.sid, c); ti = r.truth_pid - r.cand_a
        rank = 1 + int((s > s[ti]).sum()); rr.append(1 / rank if rank <= 25 else 0)
    rr = np.array(rr)
    return f'MRR {rr.mean():.3f} top1 {(rr == 1).mean():.3f}'


t = df.truth_pid.values
names = [('np_spec', 1), ('bioactive', 2), ('hmdb', 4), ('npatlas', 8), ('tcm', 16), ('vendor', 32)]
print('truth flag rates:', {n: round(float(((vf[t] & b) > 0).mean()), 3) for n, b in names})
allc = np.concatenate([np.arange(r.cand_a, r.cand_b) for r in df.itertuples()])
print('window flag rates:', {n: round(float(((vf[allc] & b) > 0).mean()), 3) for n, b in names})
med = df.truth_pop.median(); low = lambda r: r.truth_pop <= med
base = lambda s, c: 0.5 * (z(FA[s]) + z(FD[s]))
for name, sel in [('all', None), ('low-pop half', low)]:
    print('==', name)
    print('  AD + 0.25 pop               ', ev(lambda s, c: base(s, c) + 0.25 * pop[c], sel))
    for w in [0.5, 1.0, 2.0]:
        print(f'  + {w} np_spec               ', ev(lambda s, c: base(s, c) + 0.25 * pop[c] + w * ((vf[c] & 1) > 0), sel))
        print(f'  + {w} bioactive             ', ev(lambda s, c: base(s, c) + 0.25 * pop[c] + w * ((vf[c] & 2) > 0), sel))
        print(f'  + {w} (np_spec|bioactive)   ', ev(lambda s, c: base(s, c) + 0.25 * pop[c] + w * ((vf[c] & 3) > 0), sel))
    for w in [0.25, 0.5]:
        print(f'  + {w} log1p(nvend)          ', ev(lambda s, c: base(s, c) + 0.25 * pop[c] + w * nv[c], sel))

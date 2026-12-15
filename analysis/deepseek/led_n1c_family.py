import numpy as np, pandas as pd, time, json, collections
te = pd.read_parquet('data/test.parquet')
SP = {}
for (m, ad), g in te.assign(_m=te.molecule_id.astype(str)).groupby(['_m', 'adduct']):
    pr = float(np.median(pd.to_numeric(g.precursor_mz, errors='coerce')))
    mz = np.concatenate([np.asarray(x, float) for x in g.ms2_mzs])
    it = np.concatenate([np.asarray(x, float) / max(float(np.max(x)) if len(x) else 1.0, 1e-9)
                         for x in g.ms2_normalized_intensities])
    k = mz < pr - 1.5
    mz, it = mz[k], it[k]
    if not len(mz):
        continue
    kb = np.round(mz, 2)
    u, inv = np.unique(kb, return_inverse=True)
    w = np.zeros(len(u))
    np.maximum.at(w, inv, it)
    o = np.argsort(-w)[:120]
    u, w = u[o], np.sqrt(w[o])
    oo = np.argsort(u)
    SP.setdefault(m, {})[str(ad)] = (u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], pr)

def mcos_fast(a, b):
    (ma, ia_, pa), (mb, ib, pb) = a, b
    sh = pa - pb
    if abs(sh) > 200.0:
        return 0.0, 0
    cand = []
    for off in (0.0, sh):
        target = ma - off
        los = np.searchsorted(mb, target - 0.0101, 'left')
        his = np.searchsorted(mb, target + 0.0101, 'right')
        for i in range(len(ma)):
            for j in range(los[i], his[i]):
                cand.append((ia_[i] * ib[j], i, j))
    if not cand:
        return 0.0, 0
    cand.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for v, i, j in cand:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); s += v; n += 1
    return float(s), n

POS = {'[M+H]+', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+H-H2O]+'}
NEG = {'[M-H]-', '[M+CH2O2-H]-', '[M+Cl]-', '[M-H-H2O]-', '[M+FA-H]-'}
fam = lambda ad: 'P' if ad in POS else ('N' if ad in NEG else '?')
K = sorted(SP)
print('adducts', collections.Counter(ad for m in SP for ad in SP[m]))
sets = {m: set(SP[m]) for m in K}
print('same-adduct coverage mols', sum(1 for m in K if any((sets[m] & sets[o]) - set() for o in K if o != m)))
t0 = time.time()
base_edges, fam_edges = {}, {}
for x in range(len(K)):
    for y in range(x + 1, len(K)):
        A, B = K[x], K[y]
        b = f = None
        for ad in sets[A] & sets[B]:
            s, n = mcos_fast(SP[A][ad], SP[B][ad])
            if n >= 6 and s >= 0.60 and (b is None or s > b):
                b = s
        for xa in sets[A]:
            for yb in sets[B]:
                if (xa, yb) not in ((),) and fam(xa) == fam(yb) and fam(xa) != '?':
                    s, n = mcos_fast(SP[A][xa], SP[B][yb]) if (xa, yb) else (0, 0)
                    if n >= 6 and s >= 0.60 and (f is None or s > f):
                        f = s
        if b is not None:
            base_edges[(A, B)] = b
        if f is not None:
            fam_edges[(A, B)] = f
print('scored %.1fs' % (time.time() - t0))
def cov(E):
    deg = collections.Counter()
    for (a, b) in E:
        deg[a] += 1; deg[b] += 1
    return sum(1 for m in K if deg[m]), len(E), (max(deg.values()) if deg else 0)
print('same-adduct  ', cov(base_edges))
print('adduct-family', cov(fam_edges))
new = set(fam_edges) - set(base_edges)
print('new edges from family rule', len(new))
deg0 = collections.Counter()
for (a, b) in base_edges:
    deg0[a] += 1; deg0[b] += 1
newn = [m for m in K if deg0[m] == 0 and any(m in p for p in new)]
print('newly connected molecules', len(newn))
print('family score quantiles', np.round(np.quantile(list(fam_edges.values()), [.1, .5, .9]), 3))
json.dump({f'{a}|{b}': s for (a, b), s in fam_edges.items()}, open('analysis/deepseek/led_n1c_fam_edges.json', 'w'))

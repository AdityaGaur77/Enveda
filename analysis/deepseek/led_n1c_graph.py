import numpy as np, pandas as pd, time, itertools, json
# --- exact cell_15 vectorisation on the visible 400-molecule test ---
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

K = sorted(SP)
print('mols with spectra', len(K))
# prefilter pairs with |dprec| <= 200 for any shared adduct
pairs = []
for x in range(len(K)):
    for y in range(x + 1, len(K)):
        if abs(SP[K[x]][next(iter(SP[K[x]]))][2] - SP[K[y]][next(iter(SP[K[y]]))][2]) > 200:
            pass
        pairs.append((K[x], K[y]))
print('pairs', len(pairs))
t0 = time.time()
res = {}
for x, y in pairs:
    best = None
    for ad in set(SP[x]) & set(SP[y]):
        s, n = mcos_fast(SP[x][ad], SP[y][ad])
        if n >= 6 and s >= 0.60 and (best is None or s > best):
            best = s
    res[(x, y)] = best
print('scored in %.1fs' % (time.time() - t0))
E = {a: [] for a in K}
for (x, y), s in res.items():
    if s is not None:
        E[x].append((y, s)); E[y].append((x, s))
degs = [len(E[a]) for a in K]
import collections
print('connected mols', sum(1 for d in degs if d), '/', len(K), 'edges', sum(degs) // 2)
print('degree hist', dict(sorted(collections.Counter(degs).items())))
# components
seen, comps = set(), []
for a in K:
    if a in seen or not E[a]:
        continue
    st, c = [a], []
    seen.add(a)
    while st:
        u = st.pop(); c.append(u)
        for v, _ in E[u]:
            if v not in seen:
                seen.add(v); st.append(v)
    comps.append(c)
print('components', len(comps), 'sizes', sorted([len(c) for c in comps], reverse=True)[:12])
json.dump({'n': len(K), 'edges': {f'{a}|{b}': s for (a, b), s in res.items() if s is not None}}, open('analysis/deepseek/led_n1c_edges.json', 'w'))
print('saved edges')

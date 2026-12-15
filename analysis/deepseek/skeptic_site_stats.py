import pickle, sys, numpy as np, collections, hashlib
O = pickle.load(open(sys.argv[1], 'rb'))
def top1(sc, t):
    sc = np.nan_to_num(np.asarray(sc, float), nan=-1e9); w = np.flatnonzero(sc == sc.max()); return (t in w) / len(w)
zz = lambda v: (np.asarray(v, float) - np.nanmean(v)) / (np.nanstd(v) + 1e-9)
def fill(v): v = np.asarray(v, float); return np.where(np.isfinite(v), v, np.nanmin(v) if np.isfinite(v).any() else 0)
def report(tag, E):
    E = [e for e in E if e is not None]; n = len(E)
    T = collections.defaultdict(list)
    for e in E:
        s = np.asarray(e['site'], float); fin = np.isfinite(s); t = e['t']; sn = np.asarray(e['san'], float)
        T['rnd_all'].append(1 / e['n']); T['rnd_fin'].append(1 / fin.sum() if fin[t] else 0)
        T['ctrl'].append(np.mean([top1(c, t) for c in e['ctrl']])); T['site'].append(top1(s, t)); T['struct'].append(top1(e['sp'], t))
        T['san'].append(top1(sn, t)); T['san_fin'].append(top1(np.where(fin, sn, -1e9), t))
        T['san+2site'].append(top1(zz(sn) + 2 * zz(fill(s)), t)); T['san+2ctrl'].append(np.mean([top1(zz(sn) + 2 * zz(fill(c)), t) for c in e['ctrl']]))
        T['san+2struct'].append(top1(zz(sn) + 2 * zz(fill(e['sp'])), t))
        T['san_fin+2site'].append(top1(np.where(fin, zz(sn) + 2 * zz(fill(s)), -1e9), t))
        # breaks: san right at top1 and combined not
        T['brk'].append(float(top1(sn, t) == 1 and top1(zz(sn) + 2 * zz(fill(s)), t) < 1)); T['fix'].append(float(top1(sn, t) < 1 and top1(zz(sn) + 2 * zz(fill(s)), t) == 1))
    rng = np.random.default_rng(1)
    print(f'--- {tag}: targets {n}, median cands {np.median([e["n"] for e in E])}, median related {np.median([e["nfin"] for e in E])}, truth related {sum(e["tfin"] for e in E)}')
    for k, v in T.items():
        v = np.array(v); bs = [v[rng.integers(0, n, n)].sum() for _ in range(2000)]
        print(f'  {k:14s} {v.sum():6.2f}  CI [{np.quantile(bs,.025):.1f},{np.quantile(bs,.975):.1f}]')
    for a, b in (('site', 'ctrl'), ('site', 'rnd_fin'), ('site', 'struct'), ('san+2site', 'san_fin'), ('san+2site', 'san+2struct'), ('san+2site', 'san+2ctrl')):
        d = np.array(T[a]) - np.array(T[b]); bs = [d[rng.integers(0, n, n)].sum() for _ in range(2000)]
        print(f'  {a}-{b}: {d.sum():+.2f} CI [{np.quantile(bs,.025):+.1f},{np.quantile(bs,.975):+.1f}]')
report('R7 analog_gen sets', [o['r7'] for o in O])
print('VT single-step: truth generated', sum(o['vt_hit'] for o in O), 'of', len(O), '; with >=2 cands', sum(o['vt'] is not None for o in O), '; median n_vt', np.median([o['n_vt'] for o in O]))
report('VT-like single-step sets', [o['vt'] for o in O])
same = sum(bool(o['libA'] and o['libB'] and set(o['libA']) & set(o['libB'])) for o in O)
print('pairs sharing an ingest_lib', same, 'of', len(O)); print('lib counter A', collections.Counter(l for o in O for l in (o['libA'] or [])).most_common(6))
print('instruments A', collections.Counter(l for o in O for l in (o['insA'] or [])).most_common(6))
print('same instrument set', sum(bool(o['insA'] and o['insB'] and set(o['insA']) & set(o['insB'])) for o in O))

"""B task 3: negative-mode MetFrag-lite for molecules with NO positive spectrum, re-priced with controls.
Data: analysis/negmode/neg_eval.py build() (hardbench, non-example library molecules; strata np + tims).
Base B0 = z(old nn ens) + 0.5 z(pop) (stand-in; today's neural scorers are not scored on this bench).
Rules on neg-only lists: SOFT  = B0 + w z(frag_def_neg)  (the 11-08 cell form, w .25/.5/1)
                         R12   = swap ranks 1<->2 of B0 when frag_neg z(rank2) - z(rank1) > m  (rank-1-moving form)
Control: frag_neg permuted inside each list (300 draws) -> p95 of the same rule. Halves = md5(mid) mod 2.
Units = sum of reciprocal-rank change (top 25), comparable to the other B-task benches."""
import sys, hashlib, numpy as np, pandas as pd
sys.path.insert(0, 'analysis/negmode'); sys.argv = [sys.argv[0]]
import neg_eval as ne
D, M, scaf, _ = ne.build()
neg_only = M.index[(M.n_neg > 0) & (M.n_pos == 0)]
print('neg-only by stratum', M.loc[neg_only].stratum.value_counts().to_dict(), 'enveda mids', sum('enveda' in str(m).lower() for m in neg_only))
D = D[D.mid.isin(neg_only)].copy()
D['f'] = D.frag_def_neg_z.values
rng = np.random.default_rng(0)
G = [(m, g.B0.values, g.f.values, g.is_truth.values.astype(bool)) for m, g in D.groupby('mid') if g.is_truth.sum() == 1]
H = np.array([int(hashlib.md5(m.encode()).hexdigest(), 16) % 2 for m, *_ in G])
STR = np.array([M.stratum[m] for m, *_ in G])
def rr(s, y):
    r = (s > s[y][0]).sum() + 1; return 1 / r if r <= 25 else 0.
def gain(rule, f_of):
    out = []
    for (m, b, f, y), ff in zip(G, f_of):
        out.append(rule(b, ff, y) - rr(b, y))
    return np.array(out)
def soft(w): return lambda b, f, y: rr(b + w * f, y)
def r12(mg):
    def r(b, f, y):
        o = np.argsort(-b, kind='stable')
        if len(o) < 2 or f[o[1]] - f[o[0]] <= mg: return rr(b, y)
        b2 = b.copy(); b2[o[1]] = b[o[0]] + 1e-6; return rr(b2, y)
    return r
print('lists', len(G), 'base MRR', np.mean([rr(b, y) for _, b, _, y in G]).round(4), 'r1 right', sum(rr(b, y) == 1 for _, b, _, y in G))
for nm, rule in [('SOFT w.25', soft(.25)), ('SOFT w.5', soft(.5)), ('SOFT w1', soft(1.)), ('R12 m0', r12(0)), ('R12 m1', r12(1.)), ('R12 m2', r12(2.))]:
    g = gain(rule, [f for _, _, f, _ in G])
    sh = [gain(rule, [rng.permutation(f) for _, _, f, _ in G]).sum() for _ in range(300)]
    r1 = sum(1 for x in g if abs(x) > 1e-9)
    print(f'{nm:10s} changed {r1:3d} better {(g>1e-9).sum():3d} worse {(g<-1e-9).sum():3d} units {g.sum():+6.2f} | shuffled mean {np.mean(sh):+.2f} p95 {np.quantile(sh,.95):+.2f}'
          f' | halves {g[H==0].sum():+.2f}/{g[H==1].sum():+.2f} | np {g[STR=="np"].sum():+.2f} tims {g[STR=="tims"].sum():+.2f}')

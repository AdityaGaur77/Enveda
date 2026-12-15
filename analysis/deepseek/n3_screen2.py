"""N3 screen 2: tail reorders (ranks 2-25) by fixed-chemistry features + narrow promotion (ranks 2-5)."""
import sys, json, numpy as np
sys.path.insert(0, 'analysis/deepseek')
from n3_harness import build, promote, price, stats, pick_delta, jitter, halves, K, zlist
from a_lists import rr, after

D, F = build()
N = len(D); h = halves(D)
idx = {d['qk']: i for i, d in enumerate(D)}
def hg(res):
    return (sum(g for qk, j, g, t in res if h[idx[qk]] == 0) / max(1, int((h == 0).sum())),
            sum(g for qk, j, g, t in res if h[idx[qk]] == 1) / max(1, int((h == 1).sum())))

def tail_order(d, z, mode):
    """return ranks (1-based positions) of old list indices 1.. after reorder"""
    n = len(d['L'])
    tail = list(range(1, min(K + 1, n)))
    if mode == 'sort':
        order = sorted(tail, key=lambda i: -z[i])
        return [0] + order
    if mode == 'best2':  # best tail candidate to rank 2, rest keep order
        j = max(tail, key=lambda i: z[i])
        order = [0, j] + [i for i in tail if i != j]
        return order
    raise ValueError(mode)

def eval_reorder(D, F, key, sign, mode='sort', delta=None):
    out = []
    for d in D:
        qk = d['qk']; t = d['t']
        if t == 0:
            out.append((qk, 0, 0.0, t)); continue
        z = sign * zlist(F[qk][key])
        n = len(d['L'])
        order = tail_order(d, z, mode)
        # only reorder if margin vs leader (or vs rank-1 slot) exceeds delta
        if delta is not None:
            if z[order[1]] - z[0] <= delta:
                order = list(range(n))
        pos = order.index(t - 1) + 1 if (t - 1) < len(order) else t
        out.append((qk, 0, rr(pos) - rr(t), t))
    return out

def jitter_reorder(D, mode, draws=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(D); out = np.empty(draws)
    for k in range(draws):
        g = 0.0
        for d in D:
            t = d['t']
            if t == 0: continue
            z = rng.standard_normal(len(d['L']))
            order = tail_order(d, z, mode)
            pos = order.index(t - 1) + 1 if (t - 1) < len(order) else t
            g += rr(pos) - rr(t)
        out[k] = g / n
    return out

FEATS = [k for k in F[D[0]['qk']] if isinstance(F[D[0]['qk']][k], np.ndarray)]
rows = []
for mode in ('sort', 'best2'):
    for key in FEATS:
        for sign in (1, -1):
            res = eval_reorder(D, F, key, sign, mode)
            g = price(D, res)
            gf, gt = hg(res)
            rows.append(dict(mode=mode, feat=key, sign=sign, gain=g, fit=gf, test=gt))
for mode in ('sort', 'best2'):
    j = jitter_reorder(D, mode)
    print(f'jitter {mode}: mean {j.mean():+.4f} p95 {np.percentile(j,95):+.4f} p99 {np.percentile(j,99):+.4f}')
rows.sort(key=lambda r: -r['gain'])
print(f'\n{"mode":6s} {"feat":18s} sg   gain     fit     test')
for r in rows[:20]:
    print(f'{r["mode"]:6s} {r["feat"]:18s} {r["sign"]:+d} {r["gain"]:+.4f} {r["fit"]:+.4f} {r["test"]:+.4f}')
json.dump(rows, open('analysis/deepseek/work/n3_screen_reorder.json','w'), indent=1)

# narrow promotion: ranks 2..5 only
print('\n== promotion K=4 (ranks 2-5) ==')
JC={}
def jit4(nf):
    import numpy as np
    rng=np.random.default_rng(7); n=len(D); out=np.empty(2000)
    for k in range(2000):
        pick=rng.choice(n,nf,replace=False); g=0.
        for i in pick:
            d=D[i]; j=int(rng.integers(1,min(4,len(d['L'])-1)+1)); g+=after(d,j)-rr(d['t'])
        out[k]=g/n
    return out
r4=[]
for key in FEATS:
    for sign in (1,-1):
        # K=4 promotion via margin
        best=None
        for dl in np.arange(0,3.01,0.1):
            res=[]
            for d in D:
                z=sign*zlist(F[d['qk']][key]); j=int(np.argmax(z[1:min(5,len(z))]))+1
                if z[j]-z[0]>dl: res.append((d['qk'],j,after(d,j)-rr(d['t']),d['t']))
            gf=sum(g for q,j,g,t in res if h[idx[q]]==0)/max(1,int((h==0).sum()))
            nf=sum(1 for q,j,g,t in res if h[idx[q]]==0)
            if best is None or gf>best[0]: best=(gf,dl,nf)
        res=[]
        for d in D:
            z=sign*zlist(F[d['qk']][key]); j=int(np.argmax(z[1:min(5,len(z))]))+1
            if z[j]-z[0]>best[1]: res.append((d['qk'],j,after(d,j)-rr(d['t']),d['t']))
        st=stats(D,res); gf,gt=hg(res)
        if st['fires']>=5:
            r4.append(dict(feat=key,sign=sign,delta=float(best[1]),**st,fit=gf,test=gt,
                           jit95=float(np.percentile(jit4(st['fires']),95)) if st['fires']<10 else float(np.percentile(jit4(10),95))))
r4.sort(key=lambda r:-r['gain'])
for r in r4[:12]:
    print(f'{r["feat"]:18s} {r["sign"]:+d} {r["delta"]:.2f} fire {r["fires"]:3d} resc {r["rescued"]} brk {r["broke"]} '
          f'gain {r["gain"]:+.4f} fit {r["fit"]:+.4f} test {r["test"]:+.4f} j95 {r["jit95"]:+.4f}')
json.dump(r4, open('analysis/deepseek/work/n3_screen_k4.json','w'), indent=1)

"""Paired NS - A0 per noise seed (research/r1212/ns_off.py lists), plus the 3/4-only extra fires alone, with a jitter
control for the extra fires (same count, random lists not fired by A0, random same-formula challenger)."""
import sys, hashlib, numpy as np
sys.argv=[sys.argv[0]]; sys.path.insert(0,'research/r1212')
import ns_off as N
for a in (.6, 1.0, 1.5):
    D_=[]; E=[]; P95=[]; H=[]
    for seed in range(40):
        rng=np.random.default_rng(seed); D=N.lists(a,rng)
        g0={i:N.after(d,p[1])-N.rr(d['t']) for i,d in enumerate(D) if (p:=N.pick(d,4))}
        g1={i:N.after(d,p[1])-N.rr(d['t']) for i,d in enumerate(D) if (p:=N.pick(d,3))}
        D_.append(sum(g1.values())-sum(g0.values()))
        ex=[i for i in g1 if i not in g0]; E.append((len(ex),sum(g1[i]>0 for i in ex),sum(g1[i]<0 for i in ex),sum(g1[i] for i in ex)))
        pool=[i for i in range(len(D)) if i not in g0]; jit=[]
        for _ in range(200):
            s=0
            for i in rng.choice(pool,len(ex),replace=False):
                d=D[i]; fl=N.form(d['S'][0]); same=[j for j in range(1,len(d['L'])) if fl and N.form(d['S'][j])==fl] or list(range(1,len(d['L'])))
                s+=N.after(d,rng.choice(same))-N.rr(d['t'])
            jit.append(s)
        P95.append(np.quantile(jit,.95))
        H.append([sum(g1[i] for i in ex if int(hashlib.md5(D[i]['qk'].encode()).hexdigest(),16)%2==h) for h in (0,1)])
    E=np.array(E); H=np.array(H)
    print(f'a={a}: base MRR ~{np.mean([N.rr(d["t"]) for d in D]):.2f} | NS-A0 {np.mean(D_):+.2f} (seeds<0: {np.mean(np.array(D_)<0):.0%}) | extra fires {E[:,0].mean():.1f} resc {E[:,1].mean():.1f} brk {E[:,2].mean():.1f} units {E[:,3].mean():+.2f} | jitter p95 {np.mean(P95):+.2f} | halves {H[:,0].mean():+.2f}/{H[:,1].mean():+.2f}')

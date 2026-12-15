"""Pairwise model P(rank2 right | features), leave-one-out logistic on the 195 v69 bench, non-weak lists scored.
Swap when P>t; compare to R*. Control: same pipeline with shuffled labels (200 draws)."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
W='analysis/deepseek/work/'
D=pd.read_parquet(W+'r13_feats.parquet').set_index('qk').join(pd.read_parquet(W+'r13_fires.parquet').set_index('qk')[['m4']])
tr=D.trank.values.astype(float)
X=np.c_[D[['m_v10','m_v9','m_cp','m_v11','z1_v10','z1_v9','z1_cp','z1_v11','lib','n_spec','has_mh','agree_n']].fillna(0).values,
        (D.pol=='both').values,(D.pol=='neg').values]
X=(X-X.mean(0))/(X.std(0)+1e-9)
lab=(tr==2).astype(int); use=np.isin(tr,[1,2])            # train only where the 1<->2 decision matters
nonweak=(D.pol!='pos').values&(D.lib.values<0.825)
def loo(y):
    p=np.zeros(len(tr))
    for i in range(len(tr)):
        m=use.copy(); m[i]=False
        p[i]=LogisticRegression(C=0.3,max_iter=500).fit(X[m],y[m]).predict_proba(X[i:i+1])[0,1]
    return p
def gain(p,t,U):
    f=(p>t)&U; return ((tr==2)&f).sum()*0.5-((tr==1)&f).sum()*0.5, f.sum()
p=loo(lab)
for t in (.5,.6,.7,.8):
    print('model t',t,'non-weak net units, fires',gain(p,t,nonweak),' all lists',gain(p,t,D.lib.values<0.825))
print('R* non-weak',gain((D.m4.values>0).astype(float),.5,nonweak))
rng=np.random.default_rng(1); ctl=[]
for _ in range(60):
    y=lab.copy(); y[use]=rng.permutation(y[use]); ctl.append(gain(loo(y),.6,nonweak)[0])
print('shuffle control t=.6 non-weak: mean %.2f p95 %.2f'%(np.mean(ctl),np.quantile(ctl,.95)))

# fixed fire count + board base-rate stress: bench odds resc:brk -> board odds resc:(brk*k)
order=np.argsort(-np.where(nonweak,p,-1))
for k_f in (8,13,20):
    f=np.zeros(len(tr),bool); f[order[:k_f]]=True
    a,b=int(((tr==2)&f).sum()),int(((tr==1)&f).sum())
    print(f'model top{k_f} non-weak: resc {a} brk {b} noop {k_f-a-b}; break-even board r1:r2 inflation k = {a/max(b,0.5):.1f}')
f=(D.m4.values>0)&nonweak; a,b=int(((tr==2)&f).sum()),int(((tr==1)&f).sum())
print(f'R* non-weak: resc {a} brk {b}; break-even k = {a/max(b,.5):.1f}')
print('bench non-weak base r1:r2 =',int((tr[nonweak]==1).sum()),':',int((tr[nonweak]==2).sum()))

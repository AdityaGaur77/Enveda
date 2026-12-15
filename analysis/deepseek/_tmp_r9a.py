import json, numpy as np, pandas as pd
from pathlib import Path
R=Path(r'C:/Users/adity/Downloads/Enveda'); W=R/'analysis/deepseek/work'
d=json.load(open(W/'r9_pipe.json'))
res=d['results']
leak=pd.read_csv(W/'r9_sanpier_leak.csv')
leak_map=dict(zip(leak['key'].astype(str), leak['sanpier_split'].astype(str)))

def mrr25(r):
    return 1.0/r if (r is not None and r<=25) else 0.0

def stats(rows, key_rank, key_kept0=None, key_kept1=None, label=''):
    n=len(rows)
    kept0=sum(1 for r in rows if r.get('kept0')) if key_kept0 is None else sum(1 for r in rows if r[key_kept0])
    kept1=sum(1 for r in rows if r.get('kept1')) if key_kept1 is None else sum(1 for r in rows if r[key_kept1])
    ranks=[r.get(key_rank) for r in rows]
    present=[r for r in ranks if r is not None]
    top1=sum(1 for r in present if r<=1)
    top3=sum(1 for r in present if r<=3)
    top25=sum(1 for r in present if r<=25)
    mrr=sum(mrr25(r) for r in ranks)/n
    return dict(label=label,n=n,kept0=kept0,kept0r=kept0/n,kept1=kept1,kept1r=kept1/n,
                n_present=len(present),top1=top1,top3=top3,top25=top25,
                top1r=top1/n,top3r=top3/n,top25r=top25/n,mrr25_all=mrr,
                mrr25_present=(sum(mrr25(r) for r in present)/len(present) if present else 0))

# main config: san500 d100 (matches keep0/keep1/fused_rank_in_keep1 which used max_san_k/max_depth)
main=stats(res,'fused_rank_in_keep1','kept0','kept1','main_san1000_d200(actual max)')
print('MAIN (max config san1000 d200):')
for k,v in main.items(): print(' ',k,v)

# but we want the specific default config san500 d100
# extract from sweep
def sweep_stats(res, sk, dp):
    rows=[]
    for r in res:
        s=r['sweep'][f'san{sk}_d{dp}']
        rows.append(s)
    n=len(rows)
    kept0=sum(1 for x in rows if x['kept0'])
    kept1=sum(1 for x in rows if x['kept1'])
    ranks=[x['fused_rank'] for x in rows]
    present=[r for r in ranks if r is not None]
    return dict(sk=sk,dp=dp,n=n,kept0=kept0,kept0r=kept0/n,kept1=kept1,kept1r=kept1/n,
                top1=sum(1 for r in present if r<=1), top3=sum(1 for r in present if r<=3),
                top25=sum(1 for r in present if r<=25),
                top1r=sum(1 for r in present if r<=1)/n, top3r=sum(1 for r in present if r<=3)/n,
                top25r=sum(1 for r in present if r<=25)/n,
                mrr25_all=sum(mrr25(r) for r in ranks)/n,
                mrr25_present=sum(mrr25(r) for r in present)/len(present) if present else 0)

print('\nSWEEP:')
for sk in [200,500,1000]:
    for dp in [50,100,200]:
        s=sweep_stats(res,sk,dp)
        print(f" san{sk} d{dp}: kept0={s['kept0r']:.3f} kept1={s['kept1r']:.3f} top1={s['top1']} top3={s['top3']} top25={s['top25']} mrr25_all={s['mrr25_all']:.4f} mrr25_present={s['mrr25_present']:.4f}")

# leak split breakdown for main config san500 d100
print('\nLEAK SPLIT (san500 d100):')
for split_name in ['train','validation',None]:
    rows=[r for r in res if leak_map.get(r['qk'])==split_name or (split_name is None and leak_map.get(r['qk']) not in ('train','validation'))]
    if not rows: continue
    # stage0 recall at 500
    kept0=sum(1 for r in rows if r['sweep']['san500_d100']['kept0'])
    kept1=sum(1 for r in rows if r['sweep']['san500_d100']['kept1'])
    ranks=[r['sweep']['san500_d100']['fused_rank'] for r in rows]
    present=[x for x in ranks if x is not None]
    name=split_name if split_name else 'other'
    print(f' {name} n={len(rows)} san500_kept={kept0} ({kept0/len(rows):.3f}) d100_kept={kept1} ({kept1/len(rows):.3f}) top1={sum(1 for x in present if x<=1)} top3={sum(1 for x in present if x<=3)} top25={sum(1 for x in present if x<=25)} mrr25_all={sum(mrr25(x) for x in ranks)/len(rows):.4f}')

# sanpier stage0 recall by split (for all K)
print('\nSANPIER STAGE0 RECALL BY SPLIT:')
for sk in [200,500,1000]:
    for split_name in ['train','validation']:
        rows=[r for r in res if leak_map.get(r['qk'])==split_name]
        kept=sum(1 for r in rows if r['sweep'][f'san{sk}_d100']['kept0'])
        print(f' san{sk} {split_name} n={len(rows)} kept={kept} ({kept/len(rows):.3f})')

# random control: random stage0 keeps random K of n
print('\nRANDOM CONTROL:')
for sk in [200,500,1000]:
    vals=[]
    for r in res:
        n=r['n']; vals.append(min(sk,n)/n)
    print(f' random san{sk} recall={np.mean(vals):.4f}')
# random final rank control given truth survived to depth: uniform 1/dp
for dp in [50,100,200]:
    print(f' random rank in depth {dp}: top1={1/dp:.4f} top3={min(3,dp)/dp:.4f} top25={min(25,dp)/dp:.4f} mrr25={sum(1/i for i in range(1,min(25,dp)+1))/dp:.4f}')

# price with R8_SLOTS model
# load pmf logic from r8_slots_model
# For the main config san500 d100, compute pmf over 1..25 + >25
s=sweep_stats(res,500,100)
# build pmf
pmf=np.zeros(31)
ranks500_100=[r['sweep']['san500_d100']['fused_rank'] for r in res]
for rr in ranks500_100:
    if rr is None: continue
    if rr<=30: pmf[rr]+=1
pmf = pmf/len(res)  # denominator = all 104 (absent from pipeline = no contribution)
print('\nPMF san500_d100 (over all 104): top1={:.4f} top3={:.4f} top25={:.4f}'.format(pmf[1], pmf[1:4].sum(), pmf[1:26].sum()))
# use r8_slots_model style
P_ABS=0.392; Q=0.865
# rank share
P_R1,P_25,P_625 = 0.490,0.0846,0.0331
w2,w3,w45 = 71/123,34/123,18/123
rank_share={1:P_R1,2:P_25*w2,3:P_25*w3,4:P_25*w45/2,5:P_25*w45/2}
for exp in np.arange(0.5,3.0,0.005):
    w=1/(np.arange(6,26)-5)**exp; w/=w.sum()
    if (w/np.arange(6,26)).sum()<=0.121: break
for r,wi in zip(range(6,26),w): rank_share[r]=P_625*wi
def loss_present(slots):
    return sum(share*max(0.0,1/r - (1/(r+sum(1 for s in slots if s<=r)) if r+sum(1 for s in slots if s<=r)<=25 else 0.0)) for r,share in rank_share.items())
def gain_absent(slots,p,q=Q):
    # p is pmf over all queries (includes zeros for absent)
    return P_ABS*q*sum(p[j]/s for j,s in enumerate(slots,start=1))
for name,slots in [('rank2',[2]),('rank2+4+6',[2,4,6]),('rank3+5',[3,5])]:
    g=gain_absent(slots,pmf); l=loss_present(slots)
    print(f' slots {name}: gain={g:.5f} loss={l:.5f} net={g-l:.5f}')
# but need to be careful: pmf here is conditioned on our 104 timsTOF queries, not the full hidden distribution.
# Also gain uses P_ABS*Q but our pmf already includes the fact that truth may not be in pool. 
print('\n(note: pmf is over 104 timsTOF held-out queries; pricing uses R8_SLOTS base rates as in r8_slots_model.py)')

"""Cross-formula sizing on the pipeline's own leak-free SIM lists (work/out_v6*-sim*, out_v69-fair*): per molecule,
is rank 1's formula the truth's formula, is the truth formula anywhere in the top 25, and where does MRR go."""
import glob, sys, pandas as pd, numpy as np
from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
FC={}
def form(s):
    if s not in FC:
        m=Chem.MolFromSmiles(s); FC[s]=CalcMolFormula(m) if m else None
    return FC[s]
for pat in sys.argv[1:]:
    R=[];T=[]
    for d in sorted(glob.glob(pat)):
        try: R.append(pd.read_parquet(d+'/rank_rows.parquet').assign(run=d)); T.append(pd.read_csv(d+'/sim_truth.csv').assign(run=d))
        except Exception as e: print('skip',d,e)
    R=pd.concat(R); T=pd.concat(T)
    rows=[]
    for (run,mid),g in R.groupby(['run','mid']):
        t=T[(T.run==run)&(T.mid==mid)]
        if t.empty: continue
        tf=form(t.smiles.iloc[0]); g=g.sort_values('final_rank'); top=g[g.final_rank<=25]
        F=[form(s) for s in top.smiles]
        tr=top.is_truth.values.nonzero()[0]
        rows.append(dict(run=run,mid=mid,src=t.src.iloc[0],cls1=t.cls1.iloc[0],r1_ok=(F[0]==tf) if F else False,
                         tf_in=tf in F,share_tf=np.mean([f==tf for f in F]) if F else 0,rank=int(top.final_rank.values[tr[0]]) if len(tr) else 0,nform=len(set(F))))
    D=pd.DataFrame(rows); D['rr']=np.where(D['rank']>0,1/D['rank'].clip(lower=1),0)
    print(f'\n== {pat}: {len(D)} molecules, MRR {D.rr.mean():.3f}, absent {(D["rank"]==0).mean():.1%}')
    print(f' rank-1 formula = truth formula: {D.r1_ok.mean():.1%} | truth formula nowhere in top 25: {(~D.tf_in).mean():.1%} | formulas per list median {D.nform.median()}')
    print(' among absent truths: rank-1 formula wrong', f'{(~D[D["rank"]==0].r1_ok).mean():.1%}', '| truth formula not in list', f'{(~D[D["rank"]==0].tf_in).mean():.1%}')
    print(' among present-not-rank-1: rank-1 formula wrong', f'{(~D[D["rank"]>1].r1_ok).mean():.1%}')
    print(' MRR lost to wrong-formula rank-1 lists (if they had the truth at rank 1 instead):', f'{(1-D.rr)[~D.r1_ok].sum()/len(D):.3f}', 'of total loss', f'{(1-D.rr).mean():.3f}')
    print(D.groupby('src').agg(n=('mid','size'),r1_ok=('r1_ok','mean'),tf_in=('tf_in','mean'),mrr=('rr','mean')).round(3).to_string())
    D.to_parquet('research/r1212/xform_sim_'+pat.replace('/','_').replace('*','x')+'.parquet')

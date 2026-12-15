"""u6 vs r2b on ICE-covered non-weak low-lib bench lists. Bench has no ICE/GL scores, so u6 is modelled by its
4-neural part only (max-min-margin same-formula challenger, all 4 prefer it) = an UPPER set of u6 fires."""
import numpy as np, pandas as pd
D=pd.read_parquet('analysis/deepseek/work/r13_fires.parquet')
tr=D.trank.values; U=((D.pol!='pos')&(D.has_mh==1)&(D.lib<0.825)).values
def res(fire,j):          # j = challenger 0-based index per list
    f=fire&U; resc=int(sum(tr[i]==j[i]+1 for i in np.where(f)[0])); brk=int(sum(tr[i]==1 for i in np.where(f)[0]))
    units=sum((1-1/tr[i]) if tr[i]==j[i]+1 else (1/(j[i]+1)-1) if tr[i]==1 else 0 for i in np.where(f)[0])
    # leader goes to rank 2 in c2 swap (challenger removed from its old slot): truth at rank 1 -> rank 2 = -0.5
    units=sum((1-1/tr[i]) if tr[i]==j[i]+1 else (-0.5 if tr[i]==1 else 0) for i in np.where(f)[0])
    return f.sum(),resc,brk,round(units,2)
r2=D.m4.values>0; j2=np.ones(len(D),int)
u6=D.c2_m.values>0; ju=D.c2_j.values.astype(int)
print('lists in region',U.sum())
print('r2b (rank-2, 4/4)          fires,resc,brk,units',res(r2,j2))
print('u6 neural part (max-margin) fires,resc,brk,units',res(u6,ju))
print('overlap lists',int((r2&u6&U).sum()),' same challenger (c2_j==1)',int((r2&u6&U&(ju==1)).sum()))
print('u6-only lists',int((u6&~r2&U).sum()),' r2b-only lists',int((r2&~u6&U).sum()))
print(D[(r2|u6)&U][['qk','trank','c2_j','c2_m','m4','lib']].to_string(index=False))

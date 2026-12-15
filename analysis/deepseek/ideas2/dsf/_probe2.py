import sys, glob
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd, numpy as np

frames=[]
for k in range(3):
    d=pd.read_parquet(f'work/out_v69-fair{k}/rank_rows.parquet')
    d['shard']=k
    frames.append(d)
df=pd.concat(frames, ignore_index=True)
print('rows', len(df), 'mids', df.mid.nunique())

# per molecule
g=df.groupby('mid')
# truth row
tr=df[df.is_truth==1]
print('molecules with truth row', tr.mid.nunique())
print('truth sub_rank distribution:')
print(tr.sub_rank.value_counts().sort_index().head(26).to_string())
print('truth final_rank dist head:')
print(tr.final_rank.value_counts().sort_index().head(10).to_string())
print('n cands per mol quantiles', g.size().quantile([0,.25,.5,.75,1]).to_dict())
print('formula group size (rows sharing formula within mol) quantiles:')
fg=df.groupby(['mid','formula']).size()
print(fg.quantile([.25,.5,.75,.9,1]).to_dict())
# ties in fused_score within molecule
def nties(x):
    v=x.dropna().values
    return len(v)-len(np.unique(v))
print('molecules with any fused_score tie:', (g.fused_score.apply(nties)>0).sum())
# rank1 vs truth formula
r1=df[df.sub_rank==1][['mid','formula','fused_score','v_rank','e_rank','pc_rank','gl','ice','lib_max','pop']]
m=tr.merge(r1,on='mid',suffixes=('_t','_1'))
print('n merged',len(m))
print('same formula truth vs r1:', (m.formula_t==m.formula_1).mean())
print('truth v_rank==1 among truth at 2:', (m[m.sub_rank==2].v_rank_t==1).mean())
print('truth pc_rank==1 share:', (m.pc_rank_t==1).mean())
print('r1 pc_rank==1 share:', (m.pc_rank_1==1).mean())
print('truth gl>r1 gl share:', (m.gl_t>m.gl_1).mean())
print('truth pop>r1 pop share (both nonnull):')
mm=m.dropna(subset=['pop_t','pop_1'])
print((mm.pop_t>mm.pop_1).mean(), len(mm))

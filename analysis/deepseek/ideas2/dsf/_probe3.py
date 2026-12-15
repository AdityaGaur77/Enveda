import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd, numpy as np
frames=[]
for k in range(3):
    d=pd.read_parquet(f'work/out_v69-fair{k}/rank_rows.parquet'); d['shard']=k; frames.append(d)
df=pd.concat(frames, ignore_index=True)
print(df[['pop','gl','ice','lib_max','fused_score','v_rank','e_rank','pc_rank','final_rank','sub_rank']].describe(include='all').to_string())
print('pop sample', df['pop'].dropna().head().tolist(), df['pop'].map(type).value_counts().to_dict())
print('lib_max nonzero', (df.lib_max>0).mean(), 'gl notna', df.gl.notna().mean(), 'ice notna', df.ice.notna().mean())
# ties at the top: how many molecules have rank1 fused_score equal to some other row in top 5
g=df.groupby('mid')
def top_tie(x):
    x=x.sort_values('final_rank')
    top=x.final_rank.iloc[0]
    s=x.fused_score.iloc[0]
    return (x[x.final_rank<=5].fused_score==s).sum()>1
print('molecules where rank1 score ties inside top5:', g.apply(top_tie, include_groups=False).sum())
print('distinct fused scores in top5, mean:', g.apply(lambda x: x.nsmallest(5,'final_rank').fused_score.nunique(), include_groups=False).mean())

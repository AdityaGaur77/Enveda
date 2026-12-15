p=r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/r9_tims_pipe.py'
s=open(p).read()
old='''        keep1=keep0_sorted_by_cp[:min(a.max_depth,len(keep0_sorted_by_cp))]
        kept1 = truth_idx in keep1 if truth_idx is not None else False
        # stage 1: CP on keep0
        cp_scores=np.full(n,np.nan)
        cp_scores[keep0]=score_cp([smiles[i] for i in keep0], spec)
        keep0_sorted_by_cp=sorted(keep0, key=lambda i: -(cp_scores[i] if np.isfinite(cp_scores[i]) else -np.inf))
        rank_cp_in_keep0 = keep0_sorted_by_cp.index(truth_idx)+1 if (truth_idx is not None and truth_idx in keep0) else None
        keep1=keep0_sorted_by_cp[:min(a.max_depth,len(keep0_sorted_by_cp))]
        kept1 = truth_idx in keep1 if truth_idx is not None else False
'''
if old not in s:
    print('NOT FOUND')
    raise SystemExit(1)
s=s.replace(old, '''        keep1=keep0_sorted_by_cp[:min(a.max_depth,len(keep0_sorted_by_cp))]
        kept1 = truth_idx in keep1 if truth_idx is not None else False
''')
open(p,'w').write(s)
print('ok')

p=r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/r9_tims_pipe.py'
s=open(p).read()
old='''        # stage 2: V11 on keep1
        v11_scores=np.full(n,np.nan)
        v11_scores[keep1]=score_v11([smiles[i] for i in keep1], spec)
        # fused over keep1
        zcp=z(cp_scores[keep1]); zv11=z(v11_scores[keep1])
        fused=zcp+zv11
        order_fused=np.argsort(-fused, kind='stable')
        keep1_arr=np.array(keep1)
        fused_rank = int(np.where(keep1_arr[order_fused]==truth_idx)[0][0])+1 if (truth_idx is not None and truth_idx in keep1) else None
        cp_rank = int(np.where(np.array(keep0_sorted_by_cp)==truth_idx)[0][0])+1 if (truth_idx is not None and truth_idx in keep0) else None

        # sweeps (compute from scores we have)
        sweep={}
        for sk in [200,500,1000]:
            k0=order_san[:min(sk,n)].tolist()
            kept0_s = truth_idx in k0
            k0_by_cp=sorted(k0, key=lambda i: -(cp_scores[i] if np.isfinite(cp_scores[i]) else -np.inf))
            for dp in [50,100,200]:
                if sk>len(keep0) or dp>len(keep1):
                    # need larger score set than computed; mark None
                    pass
                k1=k0_by_cp[:min(dp,len(k0_by_cp))]
                kept1_s = truth_idx in k1
                # if v11 scores available for k1
                if all(i in set(keep1) for i in k1):
                    zc=z(cp_scores[k1]); zv=z(v11_scores[k1]); f=zc+zv
                    of=np.argsort(-f,kind='stable'); k1a=np.array(k1)
                    frank=int(np.where(k1a[of]==truth_idx)[0][0])+1 if (truth_idx in k1) else None
                else:
                    frank=None
                sweep[f'san{sk}_d{dp}']=dict(kept0=kept0_s, kept1=kept1_s, fused_rank=frank)'''
new='''        # stage 1: CP on keep0
        cp_scores=np.full(n,np.nan)
        cp_scores[keep0]=score_cp([smiles[i] for i in keep0], spec)
        keep0_sorted_by_cp=sorted(keep0, key=lambda i: -(cp_scores[i] if np.isfinite(cp_scores[i]) else -np.inf))
        rank_cp_in_keep0 = keep0_sorted_by_cp.index(truth_idx)+1 if (truth_idx is not None and truth_idx in keep0) else None
        keep1=keep0_sorted_by_cp[:min(a.max_depth,len(keep0_sorted_by_cp))]
        kept1 = truth_idx in keep1 if truth_idx is not None else False

        # build union of keep1 sets for all sweep combos (so V11 covers them)
        union_keep1=set()
        for sk in [200,500,1000]:
            k0s=order_san[:min(sk,n)].tolist()
            k0s_by_cp=sorted(k0s, key=lambda i: -(cp_scores[i] if np.isfinite(cp_scores[i]) else -np.inf))
            for dp in [50,100,200]:
                for idx in k0s_by_cp[:min(dp,len(k0s_by_cp))]: union_keep1.add(idx)
        union_keep1=list(union_keep1)
        # stage 2: V11 on union
        v11_scores=np.full(n,np.nan)
        if union_keep1:
            v11_scores[union_keep1]=score_v11([smiles[i] for i in union_keep1], spec)

        # fused over main keep1
        zcp=z(cp_scores[keep1]); zv11=z(v11_scores[keep1])
        fused=zcp+zv11
        order_fused=np.argsort(-fused, kind='stable')
        keep1_arr=np.array(keep1)
        fused_rank = int(np.where(keep1_arr[order_fused]==truth_idx)[0][0])+1 if (truth_idx is not None and truth_idx in keep1) else None
        cp_rank = rank_cp_in_keep0

        # sweeps
        sweep={}
        for sk in [200,500,1000]:
            k0s=order_san[:min(sk,n)].tolist()
            kept0_s = truth_idx in k0s
            k0s_by_cp=sorted(k0s, key=lambda i: -(cp_scores[i] if np.isfinite(cp_scores[i]) else -np.inf))
            for dp in [50,100,200]:
                k1s=k0s_by_cp[:min(dp,len(k0s_by_cp))]
                kept1_s = truth_idx in k1s
                if all(i in set(union_keep1) for i in k1s):
                    zc=z(cp_scores[k1s]); zv=z(v11_scores[k1s]); f=zc+zv
                    of=np.argsort(-f,kind='stable'); k1a=np.array(k1s)
                    frank=int(np.where(k1a[of]==truth_idx)[0][0])+1 if (truth_idx in k1s) else None
                else:
                    frank=None
                sweep[f'san{sk}_d{dp}']=dict(kept0=kept0_s, kept1=kept1_s, fused_rank=frank, n_union_v11=len(union_keep1))'''
if old not in s:
    print('NOT FOUND')
    # debug
    import sys; sys.exit(1)
open(p,'w').write(s.replace(old,new))
print('ok')

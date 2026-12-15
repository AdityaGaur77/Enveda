import pandas as pd, os, numpy as np, json
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
lk = pd.read_parquet(os.path.join(W,'r14p_lotus_keys.parquet'))
plant=set(lk.index[lk.plant_any]); nonplant=set(lk.index[lk.nonplant_only])
PATH=lk['pathway'].to_dict(); SUP=lk['superclass'].to_dict(); NORG=lk['n_org'].to_dict()
def cls(k): return 'plant' if k in plant else ('nonplant' if k in nonplant else 'absent')

PEPS = {'Amino acids and Peptides','Carbohydrates'}
MICRO_SUP = {'Macrolides','Nucleosides','Small peptides','Oligopeptides','Peptide alkaloids','Cyclic polyketides','Linear polyketides'}
def micro(k): return (PATH.get(k) in PEPS) or (SUP.get(k) in MICRO_SUP)

def load(nm):
    d = pd.read_csv(os.path.join(W, f'r14p_{nm}_anat.csv'))
    return d

# rebuild lists from raw files so we can do exact MRR and variant alt selection
def lists_v69():
    c = pd.read_parquet(os.path.join(W,'web1208_v69_cands.parquet'))
    out={}
    for qk,g in c.groupby('qk'):
        g=g.sort_values('final_rank')
        out[qk]=g.skey.tolist()
    return out
def lists_rows(name):
    import pickle
    s=pickle.load(open(os.path.join(W,name),'rb')); out={}
    for row in s['rows']:
        ks=[]
        for x in row['keys']:
            if x not in ks: ks.append(x)
        out[row['qk']]=ks
    return out
def lists_panel():
    pb=r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'
    mc=pd.read_parquet(os.path.join(pb,'main_candidates.parquet')); mc['molecule']=mc['molecule'].astype(str)
    out={}
    for (sc,mol),g in mc.groupby(['scenario','molecule']):
        g=g.sort_values('rank'); ks=[]
        for k in g.candidate_key:
            if k not in ks: ks.append(k)
        out[(sc,mol)]=ks
    return out

def mrr_of(lists, truths):
    v=[]
    for q,ks in lists.items():
        t=truths.get(q)
        if t is None or t not in ks[:25]: v.append(0.0)
        else: v.append(1.0/(ks.index(t)+1))
    return np.mean(v), v

def apply_rule(lists, truths, lead_ok, alt_ok):
    out={}; fires=[]
    for q,ks in lists.items():
        if not ks: out[q]=ks; continue
        alts=[i for i in range(1,min(5,len(ks))) if alt_ok(ks[i])]
        if lead_ok(ks[0]) and alts:
            j=alts[0]
            new=[ks[j]]+[ks[0]]+ks[1:j]+ks[j+1:]
            out[q]=new; fires.append((q,j,ks[0],ks[j],truths.get(q)))
        else: out[q]=ks
    return out, fires

B = lambda d: {r.qk: (r.truth if isinstance(r.truth,str) else None) for r in d.itertuples()}

# ---- build benches ----
benches={}
v69 = pd.read_csv(os.path.join(W,'r14p_v69_anat.csv'))
n209 = pd.read_csv(os.path.join(W,'r14p_np209_anat.csv'))
coco = pd.read_csv(os.path.join(W,'r14p_coco36_anat.csv'))
benches['v69']=(lists_v69(), B(v69))
benches['np209']=(lists_rows('web1208_np_scores.pkl'), B(n209))
benches['coco36']=(lists_rows('web1208_coco_scores.pkl'), B(coco))
pan_l=lists_panel()
pan=pd.read_csv(os.path.join(W,'r14p_panel_anat2.csv'))
for sc,g in pan.groupby('scenario'):
    benches['panel:'+sc]=({k:v for k,v in pan_l.items() if k[0]==sc},
                          {(sc, r.qk): (r.truth if isinstance(r.truth,str) else None) for r in g.itertuples()})

variants = {
 'V1 lead=nonplant': (lambda l: cls(l)=='nonplant', lambda a: cls(a)=='plant'),
 'V1b lead=nonplant n>=3': (lambda l: cls(l)=='nonplant' and NORG.get(l,0)>=3, lambda a: cls(a)=='plant'),
 'V2 lead=micro(nonplant)': (lambda l: cls(l)=='nonplant' and micro(l), lambda a: cls(a)=='plant'),
 'V3 lead=absent': (lambda l: cls(l)=='absent', lambda a: cls(a)=='plant'),
 'V4 lead=absent alt-only-plant': (lambda l: cls(l)=='absent', lambda a: cls(a)=='plant'),
 'V5 lead=micro(any)': (lambda l: cls(l)!='plant' and micro(l), lambda a: cls(a)=='plant'),
 'V6 lead=micro(any) alt rank<=2': (lambda l: cls(l)!='plant' and micro(l), lambda a: cls(a)=='plant'),
}
print('bench sizes', {k:(len(v[0])) for k,v in benches.items()})
res={}
for name,(lo,ao) in variants.items():
    res[name]={}
    for bn,(L,T) in benches.items():
        base,_=mrr_of(L,T)
        if name=='V4 lead=absent alt-only-plant':
            new={}; fires=[]
            for q,ks in L.items():
                alts=[i for i in range(1,min(5,len(ks))) if ao(ks[i])]
                if lo(ks[0]) and len(alts)==1:
                    j=alts[0]; new[q]=[ks[j]]+[ks[0]]+ks[1:j]+ks[j+1:]; fires.append((q,j))
                else: new[q]=ks
        else:
            new,fires=apply_rule(L,T,lo,ao)
        m,_=mrr_of(new,T)
        resc=sum(1 for q,j in [(f[0],f[1]) for f in fires] if T.get(q) and T[q] in new[q][:1])
        brk=sum(1 for q,j in [(f[0],f[1]) for f in fires] if T.get(q) and T[q] not in new[q][:1] and T[q] in L[q][:1])
        res[name][bn]=dict(fires=len(fires), resc=resc, brk=brk, base=round(base,4), new=round(m,4), dm=round(m-base,4))
for name in variants:
    print('\n==',name)
    for bn,r in res[name].items():
        print(f'  {bn:32s} fires {r["fires"]:3d} resc {r["resc"]:3d} brk {r["brk"]:3d}  MRR {r["base"]:.4f} -> {r["new"]:.4f}  d {r["dm"]:+.4f}')
json.dump(res, open(os.path.join(W,'r14p_price_variants.json'),'w'), indent=1)

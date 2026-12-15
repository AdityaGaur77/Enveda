import pandas as pd, os, numpy as np, json, pickle
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
lk = pd.read_parquet(os.path.join(W,'r14p_lotus_keys.parquet'))
plant=set(lk.index[lk.plant_any]); nonplant=set(lk.index[lk.nonplant_only])
PATH=lk['pathway'].to_dict(); SUP=lk['superclass'].to_dict(); NORG=lk['n_org'].to_dict()
tmp = lk.assign(pc=lk.plant_any.astype(int))
PSHARE_SUP = (tmp.groupby('superclass').pc.mean()).to_dict()
PSHARE_PATH = (tmp.groupby('pathway').pc.mean()).to_dict()
def cls(k): return 'plant' if k in plant else ('nonplant' if k in nonplant else 'absent')
PEPS = {'Amino acids and Peptides','Carbohydrates'}

def lists_v69():
    c = pd.read_parquet(os.path.join(W,'web1208_v69_cands.parquet')); out={}
    for qk,g in c.groupby('qk'):
        out[qk]=g.sort_values('final_rank').skey.tolist()
    return out
def lists_rows(name):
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
        ks=[]
        for k in g.sort_values('rank').candidate_key:
            if k not in ks: ks.append(k)
        out[(sc,mol)]=ks
    return out

def mrr(lists, truths):
    v=0.0
    for q,ks in lists.items():
        t=truths.get(q)
        v += (1.0/(ks.index(t)+1)) if (t and t in ks[:25]) else 0.0
    return v/len(lists)

def run(lists, truths, lead_ok, alt_ok, alt_pick='first'):
    new={}; fires=[]
    for q,ks in lists.items():
        cand=[i for i in range(1,min(5,len(ks))) if alt_ok(ks[i])]
        if ks and lead_ok(ks[0]) and cand:
            if alt_pick=='first': j=cand[0]
            else:
                j=max(cand, key=lambda i: (NORG.get(ks[i],0), -i))
            new[q]=[ks[j]]+[ks[0]]+ks[1:j]+ks[j+1:]; fires.append((q,j,ks[0],ks[j]))
        else: new[q]=ks
    base=mrr(lists,truths); m=mrr(new,truths)
    resc=sum(1 for q,j,a,b in fires if truths.get(q)==b)
    brk=sum(1 for q,j,a,b in fires if truths.get(q)==a)
    return dict(fires=len(fires),resc=resc,brk=brk,base=round(base,4),new=round(m,4),dm=round((m-base)*100,2))

# benches
v69 = pd.read_csv(os.path.join(W,'r14p_v69_anat.csv')); n209=pd.read_csv(os.path.join(W,'r14p_np209_anat.csv'))
coco = pd.read_csv(os.path.join(W,'r14p_coco36_anat.csv'))
bf = lambda d: {r.qk: (r.truth if isinstance(r.truth,str) else None) for r in d.itertuples()}
benches={'v69':(lists_v69(),bf(v69)),'np209':(lists_rows('web1208_np_scores.pkl'),bf(n209)),
         'coco36':(lists_rows('web1208_coco_scores.pkl'),bf(coco))}
pan=pd.read_csv(os.path.join(W,'r14p_panel_anat2.csv')); pan_l=lists_panel()
for sc,g in pan.groupby('scenario'):
    L={k[1]:v for k,v in pan_l.items() if k[0]==sc}
    benches['panel/'+sc]=(L, {r.qk:(r.truth if isinstance(r.truth,str) else None) for r in g.itertuples()})

def plant_ok(a, minrec=1):
    return cls(a)=='plant' and (lk['n_plant'].get(a,0)>=minrec)

variants={
 'A: lead=nonplant': (lambda l: cls(l)=='nonplant', lambda a: cls(a)=='plant'),
 'B: A + alt>=1 rec': (lambda l: cls(l)=='nonplant', lambda a: plant_ok(a,1)),
 'C: A + lead path is peptide/carb': (lambda l: cls(l)=='nonplant' and PATH.get(l) in PEPS, lambda a: cls(a)=='plant'),
 'D: A + lead sup pshare<0.5': (lambda l: cls(l)=='nonplant' and PSHARE_SUP.get(SUP.get(l),1)>0.5, lambda a: cls(a)=='plant'),
 'E: A + lead sup pshare<0.35': (lambda l: cls(l)=='nonplant' and PSHARE_SUP.get(SUP.get(l),1)>0.65, lambda a: cls(a)=='plant'),
 'F: lead;any!=plant & lead sup pshare<0.35': (lambda l: cls(l)!='plant' and PSHARE_SUP.get(SUP.get(l),1)>0.65, lambda a: cls(a)=='plant'),
 'G: lead=absent': (lambda l: cls(l)=='absent', lambda a: cls(a)=='plant'),
 'H: lead=absent & alt only plant in 2-5': (lambda l: cls(l)=='absent', lambda a: cls(a)=='plant'),
}
out={}
for vn,(lo,ao) in variants.items():
    out[vn]={}
    for bn,(L,T) in benches.items():
        if vn.startswith('H:'):
            # special: only one plant in 2-5
            new={}; fires=[]
            for q,ks in L.items():
                cand=[i for i in range(1,min(5,len(ks))) if ao(ks[i])]
                if ks and lo(ks[0]) and len(cand)==1:
                    j=cand[0]; new[q]=[ks[j]]+[ks[0]]+ks[1:j]+ks[j+1:]; fires.append((q,j,ks[0],ks[j]))
                else: new[q]=ks
            base=mrr(L,T); m=mrr(new,T)
            out[vn][bn]=dict(fires=len(fires),resc=sum(1 for q,j,a,b in fires if T.get(q)==b),brk=sum(1 for q,j,a,b in fires if T.get(q)==a),
                            base=round(base,4),new=round(m,4),dm=round((m-base)*100,2))
        else:
            out[vn][bn]=run(L,T,lo,ao)
for vn in variants:
    print('\n==',vn)
    for bn,r in out[vn].items():
        print(f'  {bn:36s} fires {r["fires"]:3d} resc {r["resc"]:3d} brk {r["brk"]:3d}  {r["base"]:.4f}->{r["new"]:.4f}  {r["dm"]:+.2f}pp')
json.dump(out,open(os.path.join(W,'r14p_price_grid.json'),'w'),indent=1)
print('\nsaved')

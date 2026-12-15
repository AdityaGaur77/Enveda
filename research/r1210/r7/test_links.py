"""R7 step: link census on the REAL hidden test spectra (data/test.parquet, 400 molecules; truths unknown).
N1C edge rule (same adduct, modified cosine >= TAU, >= 6 matched peaks; spectra prepared as cell_15/net_iso.py).
Counts links for weak-like molecules (all spectra positive) and how many links have a mass shift that matches one
known biosynthetic edit. Output research/r1210/r7/test_edges.parquet."""
import numpy as np, pandas as pd, time
te=pd.read_parquet('data/test.parquet',columns=['molecule_id','adduct','ionization_mode','precursor_mz','ms2_mzs','ms2_normalized_intensities'])
te['m']=te.molecule_id.astype(str)
pol=te.groupby('m').ionization_mode.agg(lambda s:'+'.join(sorted(set(s.str.lower().str[:3]))))
SP={}
for (m,ad),g in te.groupby(['m','adduct']):
    pr=float(np.median(g.precursor_mz))
    mz=np.concatenate([np.asarray(x,float) for x in g.ms2_mzs])
    it=np.concatenate([np.asarray(x,float)/max(float(np.max(x)) if len(x) else 1.0,1e-9) for x in g.ms2_normalized_intensities])
    k=mz<pr-1.5; mz,it=mz[k],it[k]
    if not len(mz): continue
    u,inv=np.unique(np.round(mz,2),return_inverse=True); w=np.zeros(len(u)); np.maximum.at(w,inv,it)
    o=np.argsort(-w)[:120]; u,w=u[o],np.sqrt(w[o]); oo=np.argsort(u)
    SP.setdefault(m,{})[str(ad)]=(u[oo],(w/max(np.linalg.norm(w),1e-12))[oo],pr)
def mcos(a,b):
    (ma,ia,pa),(mb,ib,pb)=a,b; sh=pa-pb
    if abs(sh)>200: return 0.0,0
    cand=[]
    for off in (0.0,sh):
        lo=np.searchsorted(mb,ma-off-0.0101,'left'); hi=np.searchsorted(mb,ma-off+0.0101,'right')
        for i in range(len(ma)):
            for j in range(lo[i],hi[i]): cand.append((ia[i]*ib[j],i,j))
    cand.sort(reverse=True); ui,uj,s,n=set(),set(),0.0,0
    for v,i,j in cand:
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j); s+=v; n+=1
    return s,n
K=sorted(SP); E=[]; t0=time.time()
for x in range(len(K)):
    for y in range(x+1,len(K)):
        best=None
        for ad in set(SP[K[x]])&set(SP[K[y]]):
            if abs(SP[K[x]][ad][2]-SP[K[y]][ad][2])>200: continue
            s,n=mcos(SP[K[x]][ad],SP[K[y]][ad])
            if n>=6 and s>=0.5 and (best is None or s>best[0]): best=(s,SP[K[x]][ad][2]-SP[K[y]][ad][2],ad)
        if best: E.append((K[x],K[y],best[0],best[1],best[2]))
E=pd.DataFrame(E,columns=['a','b','w','shift','adduct']); E.to_parquet('research/r1210/r7/test_edges.parquet')
EDITS={'O':15.9949,'CH2':14.0157,'H2':2.0157,'H2O':18.0106,'CO2':43.9898,'C2H2O acetyl':42.0106,'CH2O':30.0106,'C2H4':28.0313,
 'hexose':162.0528,'deoxyhexose':146.0579,'pentose':132.0423,'glucuronide':176.0321,'malonyl':86.0004,'coumaroyl':146.0368,
 'caffeoyl':162.0317,'galloyl':152.0110,'feruloyl':176.0473,'SO3':79.9568,'O2':31.9898,'C2H4O2? ':60.0211}
def edit(sh):
    a=abs(sh)
    for k,v in EDITS.items():
        if abs(a-v)<0.006: return k
    return None
E['edit']=E['shift'].map(edit); print(f'{time.time()-t0:.0f}s; molecules with spectra {len(K)}; edges>=0.5 {len(E)}, >=0.6 {(E.w>=0.6).sum()}')
for tau in (0.6,0.7):
    e=E[E.w>=tau]; sh=e[e['shift'].abs()>0.5]
    nodes=lambda d: set(d.a)|set(d.b)
    for grp in ('pos','neg+pos','neg'):
        G=set(pol[pol==grp].index)
        print(f'tau {tau} {grp:8s} n={len(G):3d}: any link {len(nodes(e)&G):3d} | shifted link {len(nodes(sh)&G):3d} | shifted+known edit {len(nodes(sh[sh.edit.notna()])&G):3d}')
    print('   edits:',sh.edit.value_counts().head(10).to_dict())

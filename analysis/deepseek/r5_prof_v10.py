import sys, time, numpy as np, pandas as pd, torch
from pathlib import Path
R = Path(r"C:/Users/adity/Downloads/Enveda"); EXT = R / "ext"
V10D = EXT / "jnliang__casmi26-scorer-v10-fwdfrag"; V9D = EXT / "jnliang__casmi26-scorer-v9-fwdfrag"
V7D = EXT / "jnliang__casmi26-scorer-v7-crossphys"; V7G = EXT / "jnliang__casmi26-scorer-v7-xinst"
for p in (str(V10D), str(V9D), str(V7D), str(V7G)): sys.path.insert(0, p)
import v6_phys_kit as k6, magma_v2_kit as mk, v10_fwdfrag_kit as k10
torch.set_num_threads(8); torch.set_grad_enabled(False)
sp = pd.read_parquet(R/"analysis/deepseek/work/big_depth_tims_spectra.parquet")
sp["inchikey14"]=sp.inchikey14.astype(str)
rows=[r for r in sp[sp.inchikey14==sp.inchikey14.iloc[0]].itertuples(index=False)][:1]
pool=pd.read_parquet(EXT/"ahmedberatozer__casmi26-v2-pool/pool_meta.parquet",columns=["smiles"])
rng=np.random.default_rng(0); cs=[str(s) for s in rng.choice(pool.smiles.values,300,replace=False)]
t=time.time(); gs=[k6.smiles_to_graph(s,96) for s in cs]; print("graphs %.1fs"%(time.time()-t))
t=time.time(); fis=[mk.enumerate_cleavage_v2(s,return_masks=True) for s in cs]; print("frags %.1fs"%(time.time()-t))
gb=k6.collate_graphs(gs,torch.device("cpu"))
ck=torch.load(V10D/"best_validation_v10_fwdfrag.pt",map_location="cpu",weights_only=False)
net=k10.V10TimsFwdFragGPS(ck["cfg"]); net.load_state_dict(ck["state_dict"],strict=True); net.eval()
t=time.time(); H,av,gm,adj,ae=net.encode_graphs(gb,0.0); print("encode_graphs %.1fs"%(time.time()-t))
K=300; Ag=H.shape[1]
t=time.time(); mr_l=[];ff_l=[];fm_l=[];fn_l=[]
for s,fi in zip(cs,fis):
    mr,ff,fm,fn=k10.build_frag_tensors_v10(fi,max_atoms=Ag,max_frags=256); mr_l.append(mr);ff_l.append(ff);fm_l.append(fm);fn_l.append(fn)
print("build_frag_tensors %.1fs"%(time.time()-t))
mx=max(max(fn_l),1); mret=torch.zeros((K,mx,Ag));fft=torch.zeros((K,mx,11));fvt=torch.zeros((K,mx),dtype=torch.bool)
for i in range(K):
    if fn_l[i]>0:
        mret[i,:fn_l[i],:Ag]=torch.from_numpy(mr_l[i][:,:Ag]);fft[i,:fn_l[i]]=torch.from_numpy(ff_l[i]);fvt[i,:fn_l[i]]=True
r=rows[0]; prec=float(r.precursor_mz); mz=k6.array_value(r.ms2_mzs); it=k6.array_value(r.ms2_normalized_intensities)
ad=str(r.adduct); aid=k6.adduct_to_index(ad); pi=1 if k6.parse_pol(r.ionization_mode,ad)>=0 else -1
cev,cek=k6.parse_ce(r.collision_energy_ev); _,ch=k10.get_ion_channel_offsets_v10(ad,pi)
t=time.time()
c10=net.encode_condition(torch.full((K,),aid,dtype=torch.long),torch.full((K,),float(cev)),torch.full((K,),float(cek)),
                         torch.full((K,),float(pi)),torch.ones((K,)),torch.full((K,),float(prec)))
p10=net.predict_from_graph_tokens(H,av,gm,adj,ae,mret,fft,fvt,c10,torch.from_numpy(ch).unsqueeze(0).expand(K,-1))
print("predict %.1fs"%(time.time()-t)); p10=p10.float().numpy()
t=time.time(); fg=[k10.compute_frag_channel_gate(mr_l[i],np.zeros(Ag,np.uint8),ch)[0] if fn_l[i]>0 else None for i in range(K)]
print("gate %.1fs"%(time.time()-t))
t=time.time()
for i in range(K):
    if fn_l[i]==0: continue
    k10.score_forward_v10_multi_metric(mz,it,prec,pi,ad,fm_l[i],fg[i],p10[i,:fn_l[i],:],ppm_tol=15.0,merge_da=0.003,obs_min_rel=0.002)
print("score loop %.1fs"%(time.time()-t))

"""R9: 3-stage deep pipeline on 104 timsTOF held-out queries.
Stage0: sanpier on full capped pool -> keep top SAN_K
Stage1: CP on top SAN_K -> keep top DEPTH
Stage2: V11 on top DEPTH -> fused z(CP)+z(V11)
Sweeps SAN_K in {200,500,1000}, DEPTH in {50,100,200}.
Best-validation checkpoints only. Max 1 process (RAM low).
"""
import argparse, json, math, os, sys, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
EXT = R/"ext"
WORK = R/"analysis/deepseek/work"
V10D = EXT/"jnliang__casmi26-scorer-v10-fwdfrag"
V11D = EXT/"jnliang__casmi26-scorer-v11-isomercross"
V7D  = EXT/"jnliang__casmi26-scorer-v7-crossphys"
V7G  = EXT/"jnliang__casmi26-scorer-v7-xinst"
SAN  = EXT/"sanpier__casmi-spectrum-model-v1"

def z(v):
    v=np.asarray(v,float); ok=np.isfinite(v); out=np.zeros_like(v)
    if ok.sum()>1 and v[ok].std()>1e-12: out[ok]=(v[ok]-v[ok].mean())/v[ok].std()
    return out

def rank_desc(scores, key_idx):
    # 1-based rank of key_idx among scores (higher=better), NaN = -inf
    s=np.asarray(scores,float)
    s=np.where(np.isfinite(s), s, -np.inf)
    return 1 + int((s > s[key_idx]).sum())

def mrr25(rank):
    return 1.0/rank if (rank is not None and rank<=25) else 0.0

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--q', default='r8_tims_queries.parquet')
    ap.add_argument('--cand', default='r5_pool_cands_tims.parquet')
    ap.add_argument('--spectra', default='r8_tims_spectra.parquet')
    ap.add_argument('--out', default='r9_pipe.json')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--max_san_k', type=int, default=1000)
    ap.add_argument('--max_depth', type=int, default=200)
    a=ap.parse_args()

    for p in (str(V11D), str(V10D), str(V7D), str(V7G), str(SAN)):
        if p not in sys.path: sys.path.insert(0,p)
    import torch
    torch.set_num_threads(a.threads); torch.set_grad_enabled(False)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors, rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    import v6_phys_kit as k6, magma_v2_kit as mk, v7_xinst_kit as k7, v7_crossphys_kit as k7c
    import v11_isomer_crossphys_kit as k11
    import features as sanf
    from model import SpectrumCandidateModel

    # load models (best_validation only)
    cfg=json.loads((SAN/'config.json').read_text())
    san=SpectrumCandidateModel(cfg)
    san.load_state_dict(torch.load(SAN/'best_validation_model.pt',map_location='cpu',weights_only=True)['state_dict'])
    san.eval()
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    ck=torch.load(V7D/'best_validation_crossphys.pt', map_location='cpu', weights_only=False)
    cp=k7c.V7CrossPhysHead(**ck['cfg']); cp.load_state_dict(ck['state_dict'],strict=True); cp.eval()
    ck=torch.load(V7G/'v7_g_xinst_best'/'final_model.pt', map_location='cpu', weights_only=True)
    v7g=k7.V7GraphXInst(ck['cfg']); v7g.load_state_dict(ck['state_dict'],strict=True); v7g.eval()
    ck=torch.load(V11D/'best_validation_v11_isomercross.pt', map_location='cpu', weights_only=False)
    v11=k11.V11MultiSpecIsomerCrossPhys(ck['cfg']); v11.load_state_dict(ck['state_dict'],strict=True); v11.eval()

    q=pd.read_parquet(WORK/a.q)
    cand=pd.read_parquet(WORK/a.cand)
    sp=pd.read_parquet(WORK/a.spectra)
    by_sp={k:g.to_dict('records') for k,g in sp.groupby('key')}
    by_c={k:g.reset_index(drop=True) for k,g in cand.groupby('qk')}

    # leak info
    leak=pd.read_csv(WORK/'r9_sanpier_leak.csv') if (WORK/'r9_sanpier_leak.csv').exists() else None
    leak_map={}
    if leak is not None:
        leak_map=dict(zip(leak['key'].astype(str), leak['sanpier_split'].astype(str)))

    def spec_rows(rows):
        spec=[]
        for d in rows:
            prec=float(d['precursor_mz'])
            if not np.isfinite(prec) or prec<=0: continue
            mz=k6.array_value(d['mzs']).astype(np.float64)
            it=k6.array_value(d['its']).astype(np.float64)
            if len(mz)!=len(it) or len(mz)<2: continue
            ad=str(d['adduct']); aid=k6.adduct_to_index(ad); pol=k6.parse_pol(d['pol'],ad)
            pi=1 if pol>=0 else -1
            cev,cek=k6.parse_ce(d.get('collision_energy_ev'))
            spec.append((mz,it,prec,ad,aid,pi,float(cev),float(cek)))
        return spec

    def score_sanpier(smiles_list, rows):
        recs=[]
        for d in rows:
            p,nn=sanf.peaks(np.asarray(d['mzs']), np.asarray(d['its']), float(d['precursor_mz']), cfg['max_peaks'])
            mm,aa=sanf.metadata(float(d['precursor_mz']), d.get('adduct',''), d.get('pol',''), d.get('collision_energy_ev'))
            recs.append((p,nn,mm,aa))
        if not recs: return np.full(len(smiles_list), np.nan)
        with torch.inference_mode():
            tt=[torch.as_tensor(np.array([x[j] for x in recs])) for j in range(4)]
            zz,pp=san.encode_spectra(tt[0].float(),tt[1].long(),tt[2].float(),tt[3].long())
            zq=zz.mean(0); pq=pp.mean(0)
        E=np.zeros((len(smiles_list), cfg['fp_bits']), np.float32)
        ok=np.zeros(len(smiles_list), bool)
        for i,s in enumerate(smiles_list):
            mol=Chem.MolFromSmiles(s)
            if mol is None: continue
            Chem.RemoveStereochemistry(mol)
            E[i]=gen.GetFingerprintAsNumPy(mol)+0.0; ok[i]=True
        out=np.full(len(smiles_list), np.nan)
        with torch.inference_mode():
            for st in range(0,len(smiles_list),512):
                ix=np.where(ok[st:st+512])[0]+st
                if not len(ix): continue
                fp=torch.as_tensor(E[ix],dtype=torch.float32)
                v=(san.encode_molecules(fp)@zq)/cfg['temperature'] + cfg['fp_score_weight']*(fp@pq)/cfg['fp_bits']
                out[ix]=v.cpu().numpy()
        return out

    def score_cp(smiles_list, spec):
        # returns np array length K
        K=len(smiles_list)
        gs,fis,els,fts=[],[],[],[]
        for s in smiles_list:
            gs.append(k6.smiles_to_graph(s,max_atoms=96))
            fis.append(mk.enumerate_cleavage_v2(s,return_masks=True))
            mol=Chem.MolFromSmiles(s)
            fts.append(rdMolDescriptors.CalcMolFormula(mol) if mol is not None else '')
            if mol is not None and fis[-1] is not None:
                els.append(np.array([k6.ELEM_MAP.get(a.GetAtomicNum(),0) for a in mol.GetAtoms()][:int(fis[-1]['n_atoms'])], np.uint8))
            else:
                els.append(np.zeros(1,np.uint8))
        gb=k6.collate_graphs(gs, torch.device('cpu'))
        sccp=np.zeros(K); P_CP=48; vrecs=[]
        for (mz,it,prec,ad,aid,pi,cev,cek) in spec[:16]:
            if len(mz)<3: continue
            meta4=k6.build_meta_v4(prec,cev,cek,float(pi) if abs(pi)<=1 else pi)
            m48,i48=mz,it
            if len(m48)>P_CP:
                top=np.argsort(-i48)[:P_CP]; top.sort(); m48,i48=m48[top],i48[top]
            L48=len(m48); pk48=np.zeros((P_CP,4),np.float32)
            if L48:
                pk48[:L48,0]=m48/1000.0
                pk48[:L48,1]=np.sqrt(np.clip(i48,0,1))
                pk48[:L48,2]=np.log1p(100.0*np.clip(i48,0,1))/math.log1p(100.0)
                pk48[:L48,3]=np.maximum(0.0,prec-m48)/1000.0
            vrecs.append((pk48,L48,meta4,aid,m48,i48,prec,pi,ad))
        if not vrecs: return np.full(K,np.nan)
        with torch.inference_mode():
            ha,av,_,_,_ = k7c.extract_v7g_graph_tokens(v7g, gb)
        haf=ha.float(); Ag=haf.shape[1]
        ft_c=torch.from_numpy(np.stack([k6.parse_formula_targets([f])[0][0] for f in fts]))
        x4=torch.from_numpy(np.stack([v[0] for v in vrecs]))
        l4=torch.tensor([v[1] for v in vrecs],dtype=torch.long)
        m4=torch.from_numpy(np.stack([v[2] for v in vrecs]))
        a4=torch.tensor([v[3] for v in vrecs],dtype=torch.long)
        with torch.inference_mode():
            hp_b,pv_b,_,_,_,fp_b,ql_b = k7c.extract_v7g_tokens(v7g,x4,l4,m4,a4)
        wq4=torch.softmax(ql_b.float(),dim=0).numpy()
        for bi,(pk48,L48,meta4,aid,m48,i48,prec,pi,ad) in enumerate(vrecs):
            fl1=(fp_b[bi:bi+1].float()-ft_c).abs().mean(dim=-1)
            pf_np=np.zeros((K,P_CP,Ag,6),np.float32); pp_np=np.zeros((K,P_CP,4),np.float32)
            ms_np=np.zeros((K,4),np.float32); cm_np=np.zeros((K,3),np.float32)
            for ci in range(K):
                fi=fis[ci]; na=min(Ag,int(fi['n_atoms'])) if fi is not None else 0
                cal,raw_m,cov1,fexp=mk.score_spectrum_magma_v2(m48,i48,prec,pi,ad,fi,ppm_sigma=7.0)
                ms_np[ci]=[cal,raw_m,cov1,fexp]
                nf=float(len(fi['mass'])) if fi is not None else 0.0
                nr=float(fi['n_rings']) if fi is not None else 0.0
                cm_np[ci]=[math.log1p(max(na,1))/4.5, math.log1p(nr)/2.5, math.log1p(nf/max(prec-55.0,100.0))]
                if L48>0 and na>0:
                    pf,pp=mk.build_peak_atom_cleavage_features(m48,prec,pi,ad,fi,int(fi['n_atoms']),ppm_sigma=7.0)
                    pf_np[ci,:L48,:na,:]=pf[:,:na,:]; pp_np[ci,:L48,:]=pp
            ms_t=torch.from_numpy(ms_np); cm_t=torch.from_numpy(cm_np)
            cphys=torch.cat([ms_t,(fl1.clamp_max(5.0)/5.0).unsqueeze(-1).expand(K,1),cm_t],dim=-1)
            hp_r=hp_b[bi:bi+1].float().expand(K,P_CP,-1); pv_r=pv_b[bi:bi+1].expand(K,P_CP)
            with torch.inference_mode():
                scc,_=cp(hp_r,pv_r,haf,av,torch.from_numpy(pf_np),torch.from_numpy(pp_np),cphys,ms_t[:,0])
            sccp += float(wq4[bi])*scc.float().numpy()
        return sccp

    def score_v11(smiles_list, spec):
        K=len(smiles_list)
        if not spec: return np.full(K,np.nan)
        aids=[s[4] for s in spec]; pols=[s[5] for s in spec]; ces=[s[6] for s in spec]
        sele=k11.select_diverse_spectra_indices(aids,pols,ces,[1]*len(aids),max_specs=4,rng=None)
        sps=[(spec[i][0],spec[i][1],spec[i][2],spec[i][4],spec[i][5],spec[i][6],spec[i][7],1.0) for i in sele]
        pk=k11.pack_multi_spectra_peaks(sps,max_specs=4,peaks_per_spec=32,obs_min_rel=0.002)
        mpl=max(int(pk['pk_valid'].sum()),1)
        sb={kk:torch.from_numpy(v[:mpl]).unsqueeze(0) for kk,v in pk.items()}
        frags=[]; fis=[]
        for s in smiles_list:
            fi=mk.enumerate_cleavage_v2(s,return_masks=True)
            if fi is not None and len(fi['mass'])>191:
                fi=mk.enumerate_cleavage_v2(s,max_frags_out=191,return_masks=True)
            fis.append(fi)
            frags.append(k11.build_v11_frag_arrays(fi,max_atoms=96,max_frags=192))
        mf=max(max(f[4] for f in frags),1)
        mr=torch.zeros((K,mf,96)); fm=torch.zeros((K,mf)); fc=torch.zeros((K,mf))
        fd=torch.zeros((K,mf),dtype=torch.uint8); fv=torch.zeros((K,mf),dtype=torch.bool)
        for ci,(A,B,C,D,fn) in enumerate(frags):
            if fn>0:
                mr[ci,:fn]=torch.from_numpy(A); fm[ci,:fn]=torch.from_numpy(B)
                fc[ci,:fn]=torch.from_numpy(C); fd[ci,:fn]=torch.from_numpy(D); fv[ci,:fn]=True
        with torch.inference_mode():
            lg,_,_=v11.forward_slates(sb, k6.collate_graphs([k6.smiles_to_graph(s,max_atoms=96) for s in smiles_list], torch.device('cpu')),
                                     mr,fm,fc,fd,fv,K=K,edge_drop=0.0)
        return lg[0].float().numpy()

    results=[]
    t0=time.time()
    for qi, qr in enumerate(q.itertuples(index=False)):
        qk=str(qr.key)
        g=by_c.get(qk)
        if g is None or qk not in by_sp: continue
        keys=g['ck'].astype(str).tolist(); smiles=g['smiles'].astype(str).tolist()
        rows=by_sp[qk][:3]
        spec=spec_rows(rows)
        n=len(keys)
        truth_idx = keys.index(qk) if qk in set(keys) else None
        # stage 0: sanpier all
        san_scores=score_sanpier(smiles, rows)
        order_san=np.argsort(-np.where(np.isfinite(san_scores), san_scores, -np.inf), kind='stable')
        rank_san = int(np.where(order_san==truth_idx)[0][0])+1 if truth_idx is not None else None
        # keep top max_san_k
        keep0=order_san[:min(a.max_san_k,n)].tolist()
        kept0 = truth_idx in keep0 if truth_idx is not None else False
        # stage 1: CP on keep0
        cp_scores=np.full(n,np.nan)
        cp_scores[keep0]=score_cp([smiles[i] for i in keep0], spec)
        order_cp=np.argsort(-np.where(np.isfinite(cp_scores), cp_scores, -np.inf), kind='stable')
        # but only among keep0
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
                sweep[f'san{sk}_d{dp}']=dict(kept0=kept0_s, kept1=kept1_s, fused_rank=frank, n_union_v11=len(union_keep1))
        rec=dict(qk=qk,n=n,truth_idx=truth_idx, sanpier_split=leak_map.get(qk),
                 san_rank=rank_san, kept0=kept0, kept1=kept1,
                 cp_rank_in_keep0=cp_rank, fused_rank_in_keep1=fused_rank,
                 sweep=sweep)
        results.append(rec)
        if (qi+1)%10==0:
            print(f'{qi+1}/{len(q)} done {(time.time()-t0):.0f}s', flush=True)
            (WORK/a.out).write_text(json.dumps(dict(meta=dict(n_done=len(results), max_san_k=a.max_san_k, max_depth=a.max_depth), results=results), indent=1))
    out=dict(meta=dict(n=len(results), max_san_k=a.max_san_k, max_depth=a.max_depth, secs=round(time.time()-t0,1)), results=results)
    (WORK/a.out).write_text(json.dumps(out, indent=1))
    print('saved', WORK/a.out, 'n=',len(results),'secs',round(time.time()-t0,1))

if __name__=='__main__':
    main()

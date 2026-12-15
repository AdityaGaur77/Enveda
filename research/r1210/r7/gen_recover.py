"""R7: can a linked parent's structure + the mass shift REBUILD the truth? (non-example isobench pairs, Graphify links)
For each link A-B (N1C rule, w >= TAU, |shift| > 0.5 Da): apply every one-step edit (add or remove: O, CH2, H2, sugars,
acyl groups ...) to truth(B); keep products whose mass change matches the observed shift (+-0.01 Da); hit = truth(A) among them
(InChIKey-14). k = number of distinct matching products (the regio-variants a ranker must choose from).
Oracle parent (truth(B)) = upper bound; real use has B's rank 1."""
import pickle, numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
RDLogger.DisableLog('rdApp.*')
E=pd.read_parquet('research/r1211/r6/iso_edges.parquet'); SP=pickle.load(open('research/r1211/r6/iso_spec.pkl','rb'))
ks={m.split(':')[1][:14] for m in set(E.a)|set(E.b)}
t=pq.read_table('data/train.parquet',columns=['inchikey14','normalized_smiles']).to_pandas()
SMI=t[t.inchikey14.isin(ks)].drop_duplicates('inchikey14').set_index('inchikey14').normalized_smiles.to_dict()
ADD={'OH':'[C;!H0;!$(C=O):1]>>[C:1]O','ArOH':'[cH:1]>>[c:1]O','OMe':'[OX2H:1]>>[O:1]C','NMe':'[N;!H0;!$(N=*):1]>>[N:1]C','ArMe':'[cH:1]>>[c:1]C',
 'red':'[C:1]=[C:2]>>[C:1]-[C:2]','Hex':'[OX2H:1][#6:2]>>[#6:2][O:1]C1OC(CO)C(O)C(O)C1O','dHex':'[OX2H:1][#6:2]>>[#6:2][O:1]C1OC(C)C(O)C(O)C1O',
 'Pen':'[OX2H:1][#6:2]>>[#6:2][O:1]C1OCC(O)C(O)C1O','GlcA':'[OX2H:1][#6:2]>>[#6:2][O:1]C1OC(C(=O)O)C(O)C(O)C1O','Ac':'[OX2H:1]>>[O:1]C(C)=O',
 'Mal':'[OX2H:1]>>[O:1]C(=O)CC(=O)O','Cou':'[OX2H:1]>>[O:1]C(=O)C=Cc1ccc(O)cc1','Caf':'[OX2H:1]>>[O:1]C(=O)C=Cc1ccc(O)c(O)c1',
 'Fer':'[OX2H:1]>>[O:1]C(=O)C=Cc1ccc(O)c(OC)c1','Gal':'[OX2H:1]>>[O:1]C(=O)c1cc(O)c(O)c(O)c1','SO3':'[OX2H:1]>>[O:1]S(=O)(=O)O',
 'COOH':'[CH3:1]>>[C:1](=O)O','ox':'[CH2:1][OH:2]>>[C:1]=[O:2]','epox':'[C:1]=[C:2]>>[C:1]1O[C:2]1'}
REM={'deOH':'[#6:1][OX2H]>>[#6:1]','deMeO':'[#6:1][O:2][CH3]>>[#6:1][O:2]','deMeN':'[N:1][CH3]>>[N:1]','deArMe':'[c:1][CH3]>>[c:1]',
 'ox2':'[CH:1]-[CH:2]>>[C:1]=[C:2]','deHex':'[#6:1][O:2]C1OC(CO)C(O)C(O)C1O>>[#6:1][O:2]','dedHex':'[#6:1][O:2]C1OC(C)C(O)C(O)C1O>>[#6:1][O:2]',
 'dePen':'[#6:1][O:2]C1OCC(O)C(O)C1O>>[#6:1][O:2]','deGlcA':'[#6:1][O:2]C1OC(C(=O)O)C(O)C(O)C1O>>[#6:1][O:2]','deAc':'[#6:1][O:2]C(C)=O>>[#6:1][O:2]',
 'deAcyl':'[#6:1][O:2]C(=O)C=Cc1ccccc1>>[#6:1][O:2]'}
RX={k:AllChem.ReactionFromSmarts(v) for k,v in {**ADD,**REM}.items()}
def ik14(m):
    try: return Chem.MolToInchiKey(m)[:14]
    except Exception: return None
def products(smi,shift):
    m=Chem.MolFromSmiles(smi)
    if m is None: return {}
    m0=Descriptors.ExactMolWt(m); out={}
    for nm,rx in RX.items():
        try: ps=rx.RunReactants((m,),maxProducts=200)
        except Exception: continue
        for p in ps:
            p=p[0]
            try: Chem.SanitizeMol(p)
            except Exception: continue
            if abs(Descriptors.ExactMolWt(p)-m0-shift)>0.01: continue
            k=ik14(p)
            if k: out.setdefault(k,nm)
    return out
def prec(m):
    d=SP.get(m,{}); return {ad:v[2] for ad,v in d.items()}
rows=[]
for tau in (0.6,):
    for e in E[E.w>=tau].itertuples():
        pa,pb=prec(e.a),prec(e.b); ad=set(pa)&set(pb)
        if not ad: continue
        ad=sorted(ad)[0]; sh=pa[ad]-pb[ad]
        if abs(sh)<=0.5: continue
        for A,B,s in ((e.a,e.b,sh),(e.b,e.a,-sh)):
            ka,kb=A.split(':')[1][:14],B.split(':')[1][:14]
            if ka not in SMI or kb not in SMI: continue
            P=products(SMI[kb],s)
            rows.append(dict(A=A,B=B,shift=round(s,4),w=e.w,k=len(P),hit=ka in P,edit=P.get(ka)))
R=pd.DataFrame(rows); R.to_parquet('research/r1210/r7/gen_recover.parquet')
print('directed shifted links (w>=.6):',len(R),' targets:',R.A.nunique())
print('any product with matching mass:',(R.k>0).mean().round(3),'  truth rebuilt:',R.hit.sum(),f'({R.hit.mean():.1%} of links)')
print('targets with >=1 rebuilt link:',R[R.hit].A.nunique(),'of',R.A.nunique())
print('k when hit: median',R[R.hit].k.median(),' mean',R[R.hit].k.mean().round(1),' share k=1',(R[R.hit].k==1).mean().round(2))
print('hit edits:',R[R.hit].edit.value_counts().to_dict())

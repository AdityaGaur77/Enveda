"""AN_ISO75 stage C: refined structural features + peak-subset explanation.

- sugar rings: aliphatic 5/6-ring with exactly one ring O and >=2 exocyclic O (a monosaccharide)
- MCS twice: exact bond order (constitution) and bond-order-agnostic (skeleton)
- unmatched-fragment analysis of the exact MCS (what the difference is made of)
- peak explanation: fraction of observed peaks that any sub-formula of a candidate
  formula can explain (the msgpt/MIST-style annotation), per spectrum; max/mean over spectra.
"""
import re, itertools, json
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS, rdMolDescriptors
RDLogger.DisableLog("rdApp.*")
R = Path(r"C:/Users/adity/Downloads/Enveda"); W = R/"analysis/deepseek/work"
d = pd.read_parquet(W/"iso75_pairs.parquet")

MONO = {'C':12.0,'H':1.0078250319,'N':14.0030740052,'O':15.9949146221,'P':30.97376151,'S':31.97207069,
        'F':18.99840320,'Cl':34.96885271,'Br':78.9183376,'I':126.904468,'Si':27.9769265}
SHIFT = {'[M+H]+':1.007276,'[M-H]-':-1.007276,'[M+Na]+':22.989218,'[M+NH4]+':18.033823,
         '[M+K]+':38.963158,'[M+CH2O2-H]-':44.9982,'[M+HCOO]-':44.9982,'[M+CH3COO]-':59.01385,
         '[M+Cl]-':34.9694,'[M+H2O+H]+':19.0184}

def parse_formula(f):
    return {el:int(n) if n else 1 for el,n in re.findall(r'([A-Z][a-z]?)(\d*)', str(f))}

_SUB = {}
def sub_masses(f):
    if f in _SUB: return _SUB[f]
    dd = parse_formula(f); els=[e for e in dd if e!='H']
    grids=np.array(list(itertools.product(*[range(dd[e]+1) for e in els])),dtype=np.int32).reshape(-1,len(els))
    gm=grids@np.array([MONO[e] for e in els]) if els else np.zeros(1)
    hmax=dd.get('H',0)
    _SUB[f]=(gm,hmax)
    return _SUB[f]

def explain(f, adduct, mz, it, ppm=15.0):
    if adduct not in SHIFT: return None
    gm,hmax = sub_masses(f); sh=SHIFT[adduct]; mh=MONO['H']
    mz=np.asarray(mz,float); it=np.asarray(it,float); k=it>0; mz,it=mz[k],it[k]
    if not len(mz): return None
    got=0; inten=0.0
    for m,w in zip(mz,it):
        tgt=m-sh
        h=np.rint((tgt-gm)/mh); ok=(h>=0)&(h<=hmax)
        err=np.abs(gm+h*mh-tgt)/max(m,1)*1e6; err[~ok]=np.inf
        if err.min()<=ppm:
            got+=1; inten+=w
    return got, len(mz), inten/ (it.sum() or 1.0)

# ---- sugar / ring features
def ring_atom_sets(m):
    return [tuple(r) for r in m.GetRingInfo().AtomRings()]

def sugar_rings(m):
    out=[]
    for ring in ring_atom_sets(m):
        if len(ring) not in (5,6): continue
        atoms=[m.GetAtomWithIdx(i) for i in ring]
        if sum(a.GetSymbol()=='O' for a in atoms)!=1: continue
        if any(a.GetIsAromatic() or a.GetIsAromatic() for a in atoms): continue
        if any(a.GetSymbol()=='C' and a.GetHybridization()!=Chem.HybridizationType.SP3 for a in atoms if a.GetSymbol()=='C'):
            continue
        # exocyclic O neighbours on ring carbons
        exoO=0; exoC=[]
        for i in ring:
            a=m.GetAtomWithIdx(i)
            if a.GetSymbol()!='C': continue
            for nb in a.GetNeighbors():
                if nb.GetSymbol()=='O' and nb.GetIdx() not in ring:
                    exoO+=1; exoC.append((i,nb.GetIdx()))
        if exoO>=2:
            out.append(dict(ring=ring, exoO=exoO, exoC=exoC, size=len(ring)))
    return out

def sugar_sig(sug):
    """attachment pattern: for each exocyclic O, (position around ring from ring O, partner is sugar?)"""
    ring=list(sug['ring']); Oi=[i for i in ring if True]
    return None

def describe(mid, smi):
    m=Chem.MolFromSmiles(smi)
    if m is None: return None
    ri=m.GetRingInfo()
    sizes=sorted(len(r) for r in ri.AtomRings())
    sugs=sugar_rings(m)
    return dict(mol=m, n_heavy=m.GetNumHeavyAtoms(), ring_sizes=sizes, n_rings=len(sizes),
                n_sugar=len(sugs), sugar_sizes=sorted(s['size'] for s in sugs),
                n_arom_rings=sum(1 for r in ri.AtomRings() if all(m.GetAtomWithIdx(i).GetIsAromatic() for i in r)),
                n_ring_atoms=sum(1 for a in m.GetAtoms() if a.IsInRing()))

def mcs(a,b,exact,timeout=10):
    try:
        res=rdFMCS.FindMCS([a,b],ringMatchesRingOnly=False,completeRingsOnly=False,timeout=timeout,
                           bondCompare=(rdFMCS.BondCompare.CompareOrderExact if exact else rdFMCS.BondCompare.CompareAny),
                           atomCompare=rdFMCS.AtomCompare.CompareElements)
        q=Chem.MolFromSmarts(res.smartsString) if res.numAtoms else None
        return dict(n=res.numAtoms,b=res.numBonds,q=q,smarts=res.smartsString)
    except Exception:
        return dict(n=0,b=0,q=None,smarts="")

def unmatched(m,q):
    if q is None: return None
    match=m.GetSubstructMatch(q)
    if not match: return None
    un=set(range(m.GetNumAtoms()))-set(match)
    # components of unmatched atoms induced subgraph
    comps=[]; seen=set()
    for i in un:
        if i in seen: continue
        stack=[i]; comp=[]; seen.add(i)
        while stack:
            j=stack.pop(); comp.append(j)
            for nb in m.GetAtomWithIdx(j).GetNeighbors():
                k=nb.GetIdx()
                if k in un and k not in seen: seen.add(k); stack.append(k)
        att=set()
        for j in comp:
            for nb in m.GetAtomWithIdx(j).GetNeighbors():
                if nb.GetIdx() in match: att.add(match.index(nb.GetIdx()))
        comps.append(dict(n=len(comp), el=tuple(sorted(m.GetAtomWithIdx(j).GetSymbol() for j in comp)),
                          att=tuple(sorted(att)), ring=any(m.GetAtomWithIdx(j).IsInRing() for j in comp)))
    return sorted(comps,key=lambda c:-c['n'])

# ---- spectra for the covered subset
spec={}
for k in (0,1,2):
    t=pd.read_parquet(R/f"work/msgpt/sim{k}_test.parquet",
                      columns=["molecule_id","adduct","precursor_mz","ms2_mzs","ms2_normalized_intensities"])
    for _,r in t.iterrows():
        spec.setdefault(str(r['molecule_id']),[]).append(
            (str(r['adduct']),float(r['precursor_mz']),np.asarray(r['ms2_mzs'],float),np.asarray(r['ms2_normalized_intensities'],float)))
print("spectra molecules", len(spec), "of 75", len(set(spec)&set(d.mid)))

rows=[]
for _,r in d.iterrows():
    rt,ri=describe(r['mid'],r['t_smiles']),describe(r['mid'],r['i_smiles'])
    if rt is None or ri is None: print("bad",r['mid']); continue
    me=mcs(rt['mol'],ri['mol'],True); ma=mcs(rt['mol'],ri['mol'],False)
    ut,ui=unmatched(rt['mol'],me['q']),unmatched(ri['mol'],me['q'])
    nmin=min(rt['n_heavy'],ri['n_heavy'])
    o=dict(mid=r['mid'], ship=r['ship'],
           t_ring_sizes='.'.join(map(str,rt['ring_sizes'])), i_ring_sizes='.'.join(map(str,ri['ring_sizes'])),
           t_n_sugar=rt['n_sugar'], i_n_sugar=ri['n_sugar'],
           t_sugar_sizes='.'.join(map(str,rt['sugar_sizes'])), i_sugar_sizes='.'.join(map(str,ri['sugar_sizes'])),
           t_nrings=rt['n_rings'], i_nrings=ri['n_rings'], t_arom_rings=rt['n_arom_rings'], i_arom_rings=ri['n_arom_rings'],
           mcs_exact=me['n'], mcs_exact_frac=round(me['n']/nmin,4) if nmin else 0,
           mcs_any=ma['n'], mcs_any_frac=round(ma['n']/nmin,4) if nmin else 0,
           un_t=json.dumps(ut), un_i=json.dumps(ui))
    # peak explanation on covered molecules
    if r['mid'] in spec:
        best={}
        for ad,prec,mz,it in spec[r['mid']]:
            et=explain(r['t_formula'],ad,mz[mz<prec-0.5],it[mz<prec-0.5])
            ei=explain(r['i_formula'],ad,mz[mz<prec-0.5],it[mz<prec-0.5])
            if et: best[ad]=(et,ei)
        if best:
            # spectrum with most peaks
            ad=max(best,key=lambda a: best[a][0][1])
            (et,ei)=best[ad]
            o.update(peak_adduct=ad, peaks_n=et[1], peaks_t=et[0], peaks_i=ei[0],
                     peak_frac_t=round(et[0]/max(et[1],1),4), peak_frac_i=round(ei[0]/max(ei[1],1),4),
                     peak_mean_frac_t=round(float(np.mean([v[0][0]/max(v[0][1],1) for v in best.values()])),4),
                     peak_mean_frac_i=round(float(np.mean([v[1][0]/max(v[1][1],1) for v in best.values()])),4))
    rows.append(o)
x=pd.DataFrame(rows)
x.to_parquet(W/"iso75_feats.parquet",index=False)
pd.set_option("display.width",260); pd.set_option("display.max_columns",60); pd.set_option("display.max_colwidth",80)
print(x[["mid","t_ring_sizes","i_ring_sizes","t_n_sugar","i_n_sugar","t_sugar_sizes","i_sugar_sizes",
         "mcs_exact_frac","mcs_any_frac","peaks_n","peaks_t","peaks_i"]].to_string())
print("\npeak coverage", x.peaks_n.notna().sum(), "of", len(x))

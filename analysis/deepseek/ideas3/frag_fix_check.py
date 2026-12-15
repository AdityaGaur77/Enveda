import json, sys
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"
PT = Chem.GetPeriodicTable(); HMASS = 1.007825032; TOL = 0.02
SHIFT = {"[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218, "[M+K]+": 38.963158,
         "[M+NH4]+": 1.007276, "[M+CH2O2-H]-": -1.007276,
         "[M-H2O+H]+": 1.007276 - 18.010565, "[M-H2O-H]-": -1.007276 - 18.010565,
         "[M-2H2O+H]+": 1.007276 - 36.02113}

def frag_masses(smi):
    mol = Chem.MolFromSmiles(smi)
    n = mol.GetNumAtoms()
    m = np.array([PT.GetMostCommonIsotopeMass(mol.GetAtomWithIdx(k).GetAtomicNum())
                  + mol.GetAtomWithIdx(k).GetTotalNumHs()*HMASS for k in range(n)])
    heavy = np.array([mol.GetAtomWithIdx(k).GetAtomicNum() > 1 for k in range(n)])
    adj = [[] for _ in range(n)]; edges = []
    for bd in mol.GetBonds():
        i, j = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        if heavy[i] and heavy[j] and not bd.IsInRing():
            edges.append((i, j)); adj[i].append(j); adj[j].append(i)
    tot = m.sum(); out = set()
    for (i, j) in edges:
        seen = {i}; stack = [i]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if (u == i and v == j) or (u == j and v == i): continue
                if v not in seen: seen.add(v); stack.append(v)
        ma = float(m[list(seen)].sum()); out.add(round(ma,4)); out.add(round(tot-ma,4))
    return np.array(sorted(out)), tot

def match(pred, mz, sh, deltas=(0.0,)):
    base = pred[:,None] + sh + np.array(deltas)[None,:]
    cand = np.sort(np.concatenate([base.ravel(), (base-HMASS).ravel(), (base+HMASS).ravel()]))
    ok = np.zeros(len(mz), bool)
    for k,x in enumerate(mz):
        i = np.searchsorted(cand,x); lo=max(0,i-1); hi=min(len(cand),i+2)
        if hi>lo and np.min(np.abs(cand[lo:hi]-x))<=TOL: ok[k]=True
    return ok

b = json.load(open(f"{ROOT}/work/r1bench/bench_npc.json"))
for name, deltas in (("none",(0.0,)), ("h2o",(0.0,-18.010565,18.010565)), ("full",(0.0,-18.010565,18.010565,-27.994915,-43.989829,-17.026549,-30.010565))):
    rec=[]; peak=[]
    for m in b[:200]:
        sp=None
        for s in m.get("spectra") or []:
            if s.get("adduct") in SHIFT and len(s["mz"])>=5 and (sp is None or len(s["mz"])>len(sp["mz"])): sp=s
        if sp is None: continue
        mz=np.asarray(sp["mz"],float); it=np.asarray(sp["it"],float); it=it/it.sum(); keep=mz>40; mz,it=mz[keep],it[keep]
        for c in m["cands"]:
            p,_=frag_masses(c["smiles"])
            if len(p)==0: continue
            ok=match(p,mz,SHIFT[sp["adduct"]],deltas)
            rec.append((ok*it).sum()/it.sum()); peak.append(ok.mean())
    print(name,"int recall pct",np.percentile(rec,[25,50,75,90]).round(3),"mean",np.mean(rec).round(3),
          "peak recall",np.mean(peak).round(3))
# mol0 detail
p,tot=frag_masses(b[0]["cands"][0]["smiles"])
print("mol0 total",tot,"nfrag",len(p))
print(np.round(p,2).tolist())

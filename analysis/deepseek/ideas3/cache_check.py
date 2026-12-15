import json, pickle, sys
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"
cache = pickle.load(open(f"{ROOT}/analysis/deepseek/ideas3/frag_cache.pkl", "rb"))
b = json.load(open(f"{ROOT}/work/r1bench/bench_npc.json"))
smi = b[0]["cands"][0]["smiles"]
print("cached:", np.round(cache[smi], 3)[:12].tolist(), "sum?", cache[smi].max())

PT = Chem.GetPeriodicTable()
def f2(smi):
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    n = mol.GetNumAtoms()
    m = np.array([PT.GetMostCommonIsotopeMass(mol.GetAtomWithIdx(k).GetAtomicNum()) for k in range(n)])
    heavy = np.array([mol.GetAtomWithIdx(k).GetAtomicNum() > 1 for k in range(n)])
    adj = [[] for _ in range(n)]; edges = []
    for bd in mol.GetBonds():
        i, j = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        if heavy[i] and heavy[j]:
            edges.append((i, j)); adj[i].append(j); adj[j].append(i)
    tot = m.sum(); out = set()
    for (i, j) in edges:
        seen = {i}; stack = [i]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if (u == i and v == j) or (u == j and v == i): continue
                if v not in seen: seen.add(v); stack.append(v)
        ma = float(m[list(seen)].sum())
        out.add(round(ma, 4)); out.add(round(tot - ma, 4))
    return sorted(out), tot
o, tot = f2(smi)
print("fresh:", [round(x,3) for x in o[:12]], "tot", tot)
print("cached==fresh?", np.allclose(np.array(cache[smi]), np.array(o)))

import json, sys, numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"
b = json.load(open(f"{ROOT}/work/r1bench/bench_npc.json"))
smi = b[0]["cands"][0]["smiles"]
mol = Chem.AddHs(Chem.MolFromSmiles(smi))
n = mol.GetNumAtoms()
pt = Chem.GetPeriodicTable()
m = np.array([pt.GetMostCommonIsotopeMass(mol.GetAtomWithIdx(k).GetAtomicNum()) for k in range(n)])
heavy = np.array([mol.GetAtomWithIdx(k).GetAtomicNum() > 1 for k in range(n)])
adj = [[] for _ in range(n)]; edges = []
for bd in mol.GetBonds():
    i, j = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
    if heavy[i] and heavy[j]:
        edges.append((i, j)); adj[i].append(j); adj[j].append(i)
tot = m.sum()
from rdkit.Chem import Descriptors
print("total", tot, "ExactMolWt", Descriptors.ExactMolWt(Chem.MolFromSmiles(smi)))
comps = []
for (i, j) in edges:
    seen = {i}; stack = [i]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if (u == i and v == j) or (u == j and v == i): continue
            if v not in seen: seen.add(v); stack.append(v)
    ma = m[list(seen)].sum()
    cnt = {}
    for k in seen:
        s = mol.GetAtomWithIdx(k).GetSymbol(); cnt[s] = cnt.get(s, 0) + 1
    comps.append((ma, cnt))
comps.sort()
for ma, cnt in comps[:12]:
    print(round(ma, 4), cnt)

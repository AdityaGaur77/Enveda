import json, sys
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"
b = json.load(open(f"{ROOT}/work/r1bench/bench_npc.json"))
smi = b[0]["cands"][0]["smiles"]
PT = Chem.GetPeriodicTable()
mol = Chem.AddHs(Chem.MolFromSmiles(smi))
n = mol.GetNumAtoms()
m = np.array([PT.GetMostCommonIsotopeMass(mol.GetAtomWithIdx(k).GetAtomicNum()) for k in range(n)])
heavy = np.array([mol.GetAtomWithIdx(k).GetAtomicNum() > 1 for k in range(n)])
adj = [[] for _ in range(n)]; edges = []
for bd in mol.GetBonds():
    i, j = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
    if heavy[i] and heavy[j]:
        edges.append((i, j)); adj[i].append(j); adj[j].append(i)
tot = m.sum()
for (i, j) in edges:
    seen = {i}; stack = [i]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if (u == i and v == j) or (u == j and v == i): continue
            if v not in seen: seen.add(v); stack.append(v)
    ma = float(m[list(seen)].sum())
    if abs(ma - 32.2504) < 0.01 or abs(tot - ma - 32.2504) < 0.01:
        cnt = {}
        for k in seen:
            s = mol.GetAtomWithIdx(k).GetSymbol(); cnt[s] = cnt.get(s, 0)+1
        cntc = {}
        for k in range(n):
            if k not in seen:
                s = mol.GetAtomWithIdx(k).GetSymbol(); cntc[s] = cntc.get(s, 0)+1
        print("bond", i, j, mol.GetAtomWithIdx(i).GetSymbol(), mol.GetAtomWithIdx(j).GetSymbol(),
              "ma", round(ma,4), cnt, "| complement", round(tot-ma,4), cntc)
        print("ring bond?", mol.GetBondBetweenAtoms(i,j).IsInRing())
        break

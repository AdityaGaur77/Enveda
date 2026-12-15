"""Timing + sanity: single-bond fragment masses with explicit-H graph BFS."""
import json, sys, time
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"
b = json.load(open(f"{ROOT}/work/r1bench/bench_npc.json"))
pt = Chem.GetPeriodicTable()

def frag_masses(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None, None
    mol = Chem.AddHs(mol)
    n = mol.GetNumAtoms()
    m = np.array([pt.GetMostCommonIsotopeMass(mol.GetAtomWithIdx(k).GetAtomicNum()) for k in range(n)])
    heavy = np.array([mol.GetAtomWithIdx(k).GetAtomicNum() > 1 for k in range(n)])
    adj = [[] for _ in range(n)]
    edges = []
    for bd in mol.GetBonds():
        i, j = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        if heavy[i] and heavy[j]:
            edges.append((i, j)); adj[i].append(j); adj[j].append(i)
    tot = m.sum()
    out = set()
    for (i, j) in edges:
        # BFS from i without crossing edge i-j
        seen = {i}; stack = [i]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if (u == i and v == j) or (u == j and v == i):
                    continue
                if v not in seen:
                    seen.add(v); stack.append(v)
        ma = m[list(seen)].sum()
        out.add(round(ma, 6)); out.add(round(tot - ma, 6))
    return mol.GetNumAtoms(), sorted(out)

t0 = time.time(); nc = 0
for mm in b[:40]:
    for c in mm["cands"]:
        na, fm = frag_masses(c["smiles"]); nc += 1
dt = time.time() - t0
print(f"{nc} candidates in {dt:.2f}s -> {dt/nc*1000:.2f} ms/cand")
na, fm = frag_masses(b[0]["cands"][0]["smiles"])
print("atoms(withH)", na, "nfrag", len(fm))
print([round(x, 3) for x in fm[:20]])
# adduct check: precursor 505.1926 for M 504.1843 -> +1.0073

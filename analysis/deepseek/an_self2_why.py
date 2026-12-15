"""What did the sum arm insert for the two rows where it changed the truth rank?"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
OUT = W / "an_self2"
sys.path.insert(0, str(ROOT / "analysis" / "deepseek"))
sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
import an_self2_score as S  # noqa: E402

KEYS = ["m_s5d7b2", "m_sf133d"]


def run(key):
    from rdkit import DataStructs
    S._init([])
    Chem, gen = S._ST["Chem"], S._ST["gen"]
    meta = pd.read_parquet(OUT / "meta.parquet").set_index("key")
    nb = pd.read_parquet(W / "an_slots_nb_warm.parquet")
    g = nb[nb.key == key].sort_values("prank")
    first = g.iloc[0]
    neutral = float(first.qprec) + (-1.00728 if str(first.qadduct).endswith("+") else 1.00728)
    anc = [(float(r.modcos) ** 4, str(r.smiles)) for r in g.itertuples(index=False)]

    def afp(smi):
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return gen.GetFingerprint(m)

    afps = [(w, afp(s)) for w, s in anc]
    afps = [(w, f) for w, f in afps if f is not None]
    rows = S._window(neutral)
    base = [str(x) for x in meta.loc[key, "base_smiles"]]
    bcanon = {S._canon_main(x) for x in base}
    tm = S._metric(str(meta.loc[key, "truth_smiles"]))
    cand, seen = [], set()
    for smi in rows:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        c = Chem.MolToSmiles(m)
        if c in bcanon or c in seen:
            continue
        seen.add(c)
        cand.append((smi, c, gen.GetFingerprint(m)))
    n = len(cand)
    canon = np.asarray([c[1] for c in cand])
    order = np.argsort(canon, kind="stable")
    crank = np.empty(n, np.int32)
    crank[order] = np.arange(n, dtype=np.int32)
    sims = np.asarray([[DataStructs.TanimotoSimilarity(c[2], f) for _, f in afps]
                       for c in cand], np.float32)
    w = np.asarray([x[0] for x in afps], np.float32)
    smax = (sims * w[None, :]).max(1)
    ssum = (sims * w[None, :]).sum(1)
    print(f"\n== {key} cand={n} truth={meta.loc[key, 'truth_smiles']}")
    print("base rank1:", meta.loc[key, "base_rank1"])
    for name, sc in (("max", smax), ("sum", ssum)):
        idx = np.lexsort((crank, -sc))[:5]
        print(f" {name} slots:")
        for j, i in enumerate(idx, 1):
            is_t = S._metric(cand[i][0]) == tm
            print(f"   slot{j}={2*j if j <= 5 else '?'} score={sc[i]:.4f} is_truth={is_t} "
                  f"{cand[i][0][:70]}")


for k in KEYS:
    run(k)

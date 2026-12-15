"""Audit: do pseudo anchors change the inserted set at all, even when the truth rank is fixed?"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
OUT = W / "an_self2"
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
from f47 import canonicalize_smiles_to_ik14  # noqa: E402

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
massv = np.load(PC / "pc_mass.npy", mmap_mode="r")
offv = np.load(PC / "pc_off.npy", mmap_mode="r")
bufv = np.load(PC / "pc_smiles.npy", mmap_mode="r")


def window(neutral):
    tol = float(neutral) * 10.0 * 1e-6
    lo = int(np.searchsorted(massv, float(neutral) - tol, "left"))
    hi = int(np.searchsorted(massv, float(neutral) + tol, "right"))
    o = np.asarray(offv[lo:hi + 1], np.int64)
    raw = bytes(bufv[o[0]:o[-1]])
    base = o[0]
    return [raw[o[i] - base:o[i + 1] - base].decode("ascii", "ignore") for i in range(hi - lo)]


def fp(smi):
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return GEN.GetFingerprint(m)


def canon(smi):
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def main():
    dump = pd.read_parquet(W / "an_hedge_b_warm.json") if False else None
    import json
    d = json.loads((W / "an_hedge_b_warm.json").read_text())
    meta = pd.read_parquet(OUT / "meta.parquet").set_index("key")
    pairs = pd.read_parquet(OUT / "pairs.parquet")
    nb = pd.read_parquet(W / "an_slots_nb_warm.parquet")
    cfg = pd.read_parquet(OUT / "configs.parquet").set_index("id")
    ranks = pd.read_parquet(OUT / "ranks.parquet")

    nbr = {}
    for r in pairs.itertuples(index=False):
        nbr.setdefault(str(r.a), []).append((str(r.b), float(r.cos)))
        nbr.setdefault(str(r.b), []).append((str(r.a), float(r.cos)))
    # busiest target at tau 0.6
    best = sorted(((len([1 for q, c in v if c >= 0.6]), k) for k, v in nbr.items()), reverse=True)[:3]
    print("busiest", best)

    st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
    st["mid"] = st.mid.astype(str)
    tsmi = st.drop_duplicates("mid").set_index("mid").smiles.to_dict()

    for _, k in best:
        nm = float(meta.loc[k, "base_margin"])
        tr = tsmi[k]
        tm = canonicalize_smiles_to_ik14(str(tr))
        print("\n==", k, "truth", tr, "metric", tm, "base rank1", meta.loc[k, "base_rank1"])
        g = nb[nb.key == k].sort_values("prank")
        first = g.iloc[0]
        neutral = float(first.qprec) + (-1.00728 if str(first.qadduct).endswith("+") else 1.00728)
        base = [str(x) for x in meta.loc[k, "base_smiles"]]
        bcanon = {canon(x) for x in base}
        tw = [(float(r.modcos) ** 4, fp(r.smiles)) for r in g.itertuples(index=False)]
        edges = sorted([(q, c) for q, c in nbr[k] if c >= 0.6], key=lambda x: -x[1])[:5]
        pw = [(c ** 4, fp(meta.loc[q, "base_rank1"]), q) for q, c in edges]
        rows = window(neutral)
        cand = []
        seen = set()
        for s in rows:
            cc = canon(s)
            if cc is None or cc in bcanon or cc in seen:
                continue
            seen.add(cc)
            f = fp(s)
            cand.append((s, f, cc))
        print("cand", len(cand), "pseudo edges", [(q, round(c, 3)) for q, c in edges])
        for name, anchors in (("train", tw), ("train+pseudo", tw + [(w, f) for w, f, _ in pw])):
            scores = []
            for s, f, cc in cand:
                scores.append((max(w * DataStructs.TanimotoSimilarity(f, af) for w, af in anchors), cc, s))
            scores.sort(key=lambda x: (-x[0], x[1]))
            print(f" {name}:")
            for sc, cc, s in scores[:5]:
                print(f"   {sc:.4f} twin={canonicalize_smiles_to_ik14(s) == tm} {s[:60]}")
        ship = ranks.loc[k, "train|max|allow|t0.00|none0.00"]
        pse = ranks.loc[k, "train+pseudo|max|allow|t0.60|none0.00"]
        print(" truth rank train", ship, "pseudo", pse)


if __name__ == "__main__":
    main()

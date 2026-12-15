"""AN-SELF2 mechanism audit: does the pseudo arm change the inserted *set*, and where are the
truth's metric twins? Runs only on queries with >=1 pseudo edge at tau=0.5 (184 of 307)."""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
OUT = W / "an_self2"
sys.path.insert(0, str(ROOT / "analysis" / "deepseek"))
sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
import an_self2_score as S  # noqa: E402
from f47 import canonicalize_smiles_to_ik14  # noqa: E402


def task(t):
    from rdkit import DataStructs
    key, neutral, train, pseudo, base_canons, base_rank, base_len, truth_metric, truth_hcomp = t
    Chem, gen = S._ST["Chem"], S._ST["gen"]

    def afp(smi):
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return gen.GetFingerprint(m)

    tw = [(float(w), afp(s)) for w, s in train]
    tw = [(w, f) for w, f in tw if f is not None]
    pw = [(float(c) ** 4, afp(s)) for c, s in pseudo]
    pw = [(w, f) for w, f in pw if f is not None]
    rows = S._window(neutral)
    cand, seen = [], set()
    for smi in rows:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        c = Chem.MolToSmiles(m)
        if c in base_canons or c in seen:
            continue
        seen.add(c)
        cand.append((smi, c, gen.GetFingerprint(m), S._hcomp_mol(m)))
    n = len(cand)
    if n == 0:
        return None
    canon = np.asarray([c[1] for c in cand])
    order = np.argsort(canon, kind="stable")
    crank = np.empty(n, np.int32)
    crank[order] = np.arange(n, dtype=np.int32)

    tr_sims = np.asarray([DataStructs.BulkTanimotoSimilarity(c[2], [f for _, f in tw])
                          for c in cand], np.float32) if tw else np.zeros((n, 1), np.float32)
    S_tr = tr_sims * np.asarray([w for w, _ in tw], np.float32)[None, :] if tw else tr_sims
    score_train = S_tr.max(1) if tw else np.zeros(n, np.float32)
    if pw:
        ps_sims = np.asarray([DataStructs.BulkTanimotoSimilarity(c[2], [f for _, f in pw])
                              for c in cand], np.float32)
        S_ps = ps_sims * np.asarray([w for w, _ in pw], np.float32)[None, :]
        score_ps = np.maximum(score_train[:, None], S_ps).max(1)
        score_ps_sum = S_tr.sum(1) + S_ps.sum(1)
    else:
        score_ps = score_train
        score_ps_sum = S_tr.sum(1) if tw else np.zeros(n, np.float32)

    def top5(sc):
        idx = np.lexsort((crank, -sc))[:5]
        return [cand[i][1] for i in idx]

    def ranks(sc):
        pos = np.empty(n, np.int32)
        pos[np.lexsort((crank, -sc))] = np.arange(1, n + 1)
        return pos

    a, b, bs = top5(score_train), top5(score_ps), top5(score_ps_sum)
    twins = [i for i, (smi, c, f, h) in enumerate(cand)
             if h == truth_hcomp and S._metric(smi) == truth_metric]
    rt, rp, rs = ranks(score_train), ranks(score_ps), ranks(score_ps_sum)
    return dict(key=key, n=n, set_diff=int(len(set(a) ^ set(b))),
                set_diff_sum=int(len(set(a) ^ set(bs))),
                twins=len(twins),
                twin_rank_train=(min(int(rt[i]) for i in twins) if twins else 0),
                twin_rank_pseudo=(min(int(rp[i]) for i in twins) if twins else 0),
                twin_rank_sum=(min(int(rs[i]) for i in twins) if twins else 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    S._init([])
    meta = pd.read_parquet(OUT / "meta.parquet").set_index("key")
    pairs = pd.read_parquet(OUT / "pairs.parquet")
    nb = pd.read_parquet(W / "an_slots_nb_warm.parquet")
    anc = {}
    for row in nb.itertuples(index=False):
        anc.setdefault(str(row.key), []).append((float(row.modcos) ** 4, str(row.smiles),
                                                 str(row.qadduct), float(row.qprec)))
    nbr = {}
    for row in pairs.itertuples(index=False):
        nbr.setdefault(str(row.a), []).append((str(row.b), float(row.cos)))
        nbr.setdefault(str(row.b), []).append((str(row.a), float(row.cos)))
    st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
    st["mid"] = st.mid.astype(str)
    tsmi = st.drop_duplicates("mid").set_index("mid").smiles.to_dict()
    rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet")
                    for k in range(3)], ignore_index=True)
    tasks = []
    for k in meta.index:
        edges = sorted([(q, c) for q, c in nbr.get(k, []) if c >= 0.5],
                       key=lambda x: (-x[1], x[0]))[:5]
        if not edges:
            continue
        g = rk[rk.mid.astype(str) == k].sort_values("final_rank")
        g = g[(g.final_rank >= 1) & (g.final_rank <= 25)]
        base = [str(s) for s in g.smiles]
        bcanon = {S._canon_main(x) for x in base}
        tm = canonicalize_smiles_to_ik14(str(tsmi[k]))
        th = S.heavy_atom_composition(str(tsmi[k]))
        r = 0
        for i, s in enumerate(base, 1):
            if canonicalize_smiles_to_ik14(s) == tm:
                r = i
                break
        first = anc[k][0]
        neutral = first[3] + (-1.00728 if first[2].endswith("+") else 1.00728)
        pseudo = [(c, str(meta.loc[q, "base_rank1"])) for q, c in edges]
        tasks.append((k, neutral, [(w, s) for w, s, _, _ in anc[k]], pseudo, bcanon, r,
                      len(base), tm, th))
    print("tasks", len(tasks), flush=True)
    with Pool(a.workers, initializer=S._init, initargs=([],)) as P:
        res = [r for r in P.map(task, tasks, chunksize=1) if r is not None]
    df = pd.DataFrame(res)
    df.to_parquet(OUT / "mechanism.parquet", index=False)
    print("rows", len(df))
    print("inserted sets differ (train max vs +pseudo max):",
          int((df.set_diff > 0).sum()), "/", len(df), "max symdiff", int(df.set_diff.max()))
    print("inserted sets differ (train max vs +pseudo sum):",
          int((df.set_diff_sum > 0).sum()), "/", len(df))
    w = df[df.twins > 0]
    print("rows with a metric twin in window:", len(w), "twins total",
          int(w.twins.sum()) if len(w) else 0)
    if len(w):
        print(w[["key", "twins", "twin_rank_train", "twin_rank_pseudo", "twin_rank_sum"]]
              .to_string(index=False))


if __name__ == "__main__":
    main()

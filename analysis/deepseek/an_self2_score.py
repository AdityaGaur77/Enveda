"""AN-SELF2 step 2: score every arm once over the 307 SIM query tier windows.

For each query: build the +/-10 ppm PubChem candidate window once, fingerprint each unique
stereo-stripped canonical structure once, and keep Tanimoto similarity to every anchor the
arm grid can use (5 train anchors, up to 5 pseudo labels, up to 5 oracle labels). Then every
(config x gate x aggregation x label-rule) arm is a cheap vector operation on that matrix,
and the only thing saved is each arm's resulting truth rank (the shipped merge is fixed at
output ranks 2,4,6,8,10, so a non-truth insertion cannot move a truth already in the base).

Pseudo anchors: an edge (t, q) from an_self2_graph.py (modified cosine, >=6 peaks, same
adduct) contributes q's shipped rank-1 structure as an anchor for t, weight cos^4, capped at
the 5 strongest edges. Oracle arms use q's true structure instead (upper bound, unshippable).

Run: py -3.14 -X utf8 analysis/deepseek/an_self2_score.py --workers 8
"""
import argparse
import hashlib
import json
import sys
import time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
OUT = W / "an_self2"
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
PPM = 10.0
sys.path.insert(0, str(ROOT / "analysis" / "deepseek"))
sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
from an_self2_arms import POSITIONS, build_configs, merge_truth_rank  # noqa: E402
from f47 import canonicalize_smiles_to_ik14, heavy_atom_composition  # noqa: E402

_ST = {}


def _init(cfg):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    _ST["Chem"] = Chem
    _ST["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _ST["mass"] = np.load(PC / "pc_mass.npy", mmap_mode="r")
    _ST["off"] = np.load(PC / "pc_off.npy", mmap_mode="r")
    _ST["buf"] = np.load(PC / "pc_smiles.npy", mmap_mode="r")
    _ST["cfg"] = cfg


def _window(neutral):
    mass, off, buf = _ST["mass"], _ST["off"], _ST["buf"]
    tol = float(neutral) * PPM * 1e-6
    lo = int(np.searchsorted(mass, float(neutral) - tol, "left"))
    hi = int(np.searchsorted(mass, float(neutral) + tol, "right"))
    if hi <= lo:
        return []
    o = np.asarray(off[lo:hi + 1], np.int64)
    raw = bytes(buf[o[0]:o[-1]])
    base = o[0]
    return [raw[o[i] - base:o[i + 1] - base].decode("ascii", "ignore") for i in range(hi - lo)]


@lru_cache(maxsize=400000)
def _metric(smi):
    return canonicalize_smiles_to_ik14(smi)


def _hcomp_mol(mol):
    counts = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != "H":
            counts[sym] = counts.get(sym, 0) + 1
    return tuple(sorted(counts.items()))


def _canon_main(smi):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def score_task(task):
    from rdkit import DataStructs
    (key, neutral, train, pseudo, oracle, base_canons, base_rank, base_len,
     t_r1_smi, truth_metric, truth_hcomp, t_margin) = task
    cfg = _ST["cfg"]
    Chem, gen = _ST["Chem"], _ST["gen"]

    def afp(smi):
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return gen.GetFingerprint(m)

    train_fps, train_w = [], []
    for w, smi in train:
        f = afp(smi)
        if f is not None:
            train_fps.append(f)
            train_w.append(float(w))
    t_r1_fp = afp(t_r1_smi) if t_r1_smi else None

    pseudo_fps, pseudo_w, pseudo_meta = [], [], []
    for p in pseudo:
        f = afp(p["label"])
        if f is None:
            continue
        pseudo_fps.append(f)
        pseudo_w.append(float(p["cos"]) ** 4)
        q = dict(p)
        q["agree"] = (DataStructs.TanimotoSimilarity(t_r1_fp, f)
                      if t_r1_fp is not None else 0.0)
        pseudo_meta.append(q)

    oracle_fps, oracle_w, oracle_meta = [], [], []
    for o in oracle:
        f = afp(o["smi"])
        if f is None:
            continue
        oracle_fps.append(f)
        oracle_w.append(float(o["cos"]) ** 4)
        q = dict(o)
        q["agree"] = (DataStructs.TanimotoSimilarity(t_r1_fp, f)
                      if t_r1_fp is not None else 0.0)
        p = o.get("sig")
        q["nb_margin"] = p["nb_margin"] if p else 0.0
        q["nb_top1cos"] = p["nb_top1cos"] if p else 0.0
        oracle_meta.append(q)

    rows = _window(neutral)
    nT, nP, nO = len(train_fps), len(pseudo_fps), len(oracle_fps)
    if not rows or (nT + nP + nO) == 0:
        return dict(key=key, ranks=np.full(len(cfg), base_rank, np.int16), n_cand=0,
                    n_pseudo=len(pseudo_meta))

    A_fps = train_fps + pseudo_fps + oracle_fps
    sims, canons, hs, smis = [], [], [], []
    seen = set()
    for smi in rows:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        c = Chem.MolToSmiles(m)
        if c in base_canons or c in seen:
            continue
        seen.add(c)
        fp = gen.GetFingerprint(m)
        sims.append(DataStructs.BulkTanimotoSimilarity(fp, A_fps))
        canons.append(c)
        hs.append(_hcomp_mol(m))
        smis.append(smi)
    n = len(canons)
    if n == 0:
        return dict(key=key, ranks=np.full(len(cfg), base_rank, np.int16), n_cand=0,
                    n_pseudo=len(pseudo_meta))

    S = np.asarray(sims, np.float32)
    canon_arr = np.asarray(canons)
    order = np.argsort(canon_arr, kind="stable")
    crank = np.empty(n, np.int32)
    crank[order] = np.arange(n, dtype=np.int32)

    def active(c):
        cols, w = [], []
        if c["src"] in ("train", "train+pseudo", "train+oracle"):
            cols.extend(range(0, nT))
            w.extend(train_w)
        if c["src"] in ("pseudo", "train+pseudo") and nP:
            for j, p in enumerate(pseudo_meta):
                if p["cos"] < c["tau"]:
                    continue
                if c["label"] == "strict" and p.get("is_t_truth"):
                    continue
                kind, thr = c["gate"]
                if kind == "agree" and p["agree"] < thr:
                    continue
                if kind == "nb_margin" and p["nb_margin"] < thr:
                    continue
                if kind == "nb_top1cos" and p["nb_top1cos"] < thr:
                    continue
                if kind == "t_margin" and (t_margin or 0.0) < thr:
                    continue
                cols.append(nT + j)
                w.append(pseudo_w[j])
        if c["src"] in ("oracle", "train+oracle") and nO:
            for j, p in enumerate(oracle_meta):
                if p["cos"] < c["tau"]:
                    continue
                kind, thr = c["gate"]
                if kind == "t_margin" and (t_margin or 0.0) < thr:
                    continue
                if kind == "agree" and p["agree"] < thr:
                    continue
                if kind == "nb_margin" and p["nb_margin"] < thr:
                    continue
                if kind == "nb_top1cos" and p["nb_top1cos"] < thr:
                    continue
                cols.append(nT + nP + j)
                w.append(oracle_w[j])
        return cols, w

    cache = {}
    top5 = []
    for c in cfg:
        cols, w = active(c)
        if not cols:
            top5.append(np.zeros(5, np.int64))
            continue
        key_c = (c["agg"], tuple(cols))
        score = cache.get(key_c)
        if score is None:
            ww = np.asarray(w, np.float32)
            sub = S[:, np.asarray(cols, np.int64)] * ww[None, :]
            score = sub.max(1) if c["agg"] == "max" else sub.sum(1)
            cache[key_c] = score
        idx = np.lexsort((crank, -score))[:5]
        top5.append(np.pad(idx, (0, 5 - len(idx)), constant_values=-1))

    union = sorted({int(i) for arr in top5 for i in arr if i >= 0})
    is_truth = np.zeros(n, bool)
    for i in union:
        if hs[i] == truth_hcomp:
            is_truth[i] = (_metric(smis[i]) == truth_metric)

    ranks = np.zeros(len(cfg), np.int16)
    for j, (arr, c) in enumerate(zip(top5, cfg)):
        cols, _ = active(c)
        n_ins = 0 if not cols else min(5, n)
        flags = [bool(is_truth[i]) if i >= 0 else False for i in arr]
        ranks[j] = merge_truth_rank(base_rank, base_len, flags, n_ins)
    return dict(key=key, ranks=ranks, n_cand=n, n_pseudo=len(pseudo_meta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()

    dump = json.loads((W / "an_hedge_b_warm.json").read_text(encoding="utf-8"))
    keys = [str(r["key"]) for r in dump["rows"] if r.get("status") == "ok"]
    if a.limit:
        keys = keys[:a.limit]
    meta = pd.read_parquet(OUT / "meta.parquet").set_index("key")
    pairs = pd.read_parquet(OUT / "pairs.parquet")

    st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
    st["mid"] = st.mid.astype(str)
    truth_smi = st.drop_duplicates("mid").set_index("mid").smiles.to_dict()

    rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet")
                    for k in range(3)], ignore_index=True)
    base_info, truth_metric, truth_hcomp = {}, {}, {}
    for k in keys:
        g = rk[rk.mid.astype(str) == k].sort_values("final_rank")
        g = g[(g.final_rank >= 1) & (g.final_rank <= 25)]
        base = [str(s) for s in g.smiles]
        tm = _metric(str(truth_smi[k]))
        truth_metric[k] = tm
        truth_hcomp[k] = heavy_atom_composition(str(truth_smi[k]))
        r = 0
        for i, smi in enumerate(base, 1):
            if _metric(smi) == tm:
                r = i
                break
        base_info[k] = dict(base=base, rank=r, canon={c for c in (_canon_main(x) for x in base) if c})
    print("base truth rank", pd.Series([v["rank"] for v in base_info.values()]).value_counts()
          .sort_index().to_dict(), flush=True)

    nb = pd.read_parquet(W / "an_slots_nb_warm.parquet")
    anc = {}
    for row in nb.itertuples(index=False):
        anc.setdefault(str(row.key), []).append(
            (float(row.modcos) ** 4, str(row.smiles), str(row.qadduct), float(row.qprec)))

    nbr = {}
    for row in pairs.itertuples(index=False):
        nbr.setdefault(str(row.a), []).append((str(row.b), float(row.cos)))
        nbr.setdefault(str(row.b), []).append((str(row.a), float(row.cos)))

    bmargin = {str(r["key"]): float(meta.loc[str(r["key"]), "base_margin"])
               for r in dump["rows"] if r.get("status") == "ok"}
    top1cos = {str(r["key"]): float(r["top1_cos"])
               for r in dump["rows"] if r.get("status") == "ok"}

    tasks = []
    for k in keys:
        if k not in anc or k not in base_info:
            continue
        lst = sorted(nbr.get(k, []), key=lambda x: (-x[1], x[0]))[:5]
        lst = [(q, c) for q, c in lst if c >= 0.5 and q in truth_metric]
        pseudo, oracle = [], []
        for q, c in lst:
            lbl = str(meta.loc[q, "base_rank1"])
            lm = _metric(lbl)
            pseudo.append(dict(q=q, cos=c, label=lbl, is_t_truth=(lm == truth_metric[k]),
                               nb_margin=bmargin.get(q, 0.0),
                               nb_top1cos=top1cos.get(q, 0.0)))
            oracle.append(dict(q=q, cos=c, smi=str(truth_smi[q]),
                               sig=dict(nb_margin=bmargin.get(q, 0.0),
                                        nb_top1cos=top1cos.get(q, 0.0))))
        first = anc[k][0]
        sign = -1.00728 if first[2].endswith("+") else 1.00728
        neutral = first[3] + sign
        tasks.append((k, neutral, [(w, s) for w, s, _, _ in anc[k]], pseudo, oracle,
                      base_info[k]["canon"], base_info[k]["rank"], len(base_info[k]["base"]),
                      str(meta.loc[k, "base_rank1"]), truth_metric[k], truth_hcomp[k],
                      bmargin.get(k, 0.0)))

    fit = {k for k in keys if int(hashlib.md5(str(k).encode()).hexdigest(), 16) % 2 == 0}
    tvals = [bmargin[k] for k in fit if k in bmargin]
    nvals = [p["nb_margin"] for t in tasks if t[0] in fit for p in t[3]]
    thr = {"t_margin": {q: float(np.quantile(tvals, q)) for q in (0.5, 0.7, 0.9)},
           "nb_margin": ({q: float(np.quantile(nvals, q)) for q in (0.5, 0.7, 0.9)}
                         if nvals else {q: 0.0 for q in (0.5, 0.7, 0.9)})}
    print("fit n", len(fit), "t_margin thr", {k: round(v, 3) for k, v in thr["t_margin"].items()},
          "nb_margin thr", {k: round(v, 3) for k, v in thr["nb_margin"].items()}, flush=True)

    cfg = build_configs()
    for c in cfg:
        kind, v = c["gate"]
        c["thr"] = thr.get(kind, {}).get(v, v) if kind in ("t_margin", "nb_margin") else v
    print("configs", len(cfg), "tasks", len(tasks), "workers", a.workers, flush=True)

    with Pool(a.workers, initializer=_init, initargs=(cfg,)) as P:
        res = P.map(score_task, tasks, chunksize=1)
    print("scored", len(res), "wall", round(time.time() - t0, 1), flush=True)

    keys_ok = [r["key"] for r in res]
    df = pd.DataFrame(np.stack([r["ranks"] for r in res]), index=keys_ok,
                      columns=[c["id"] for c in cfg])
    df.index.name = "key"
    df.to_parquet(OUT / "ranks.parquet")
    pd.DataFrame([dict(key=r["key"], n_cand=r["n_cand"], n_pseudo=r["n_pseudo"]) for r in res]
                 ).to_parquet(OUT / "score_info.parquet", index=False)
    pd.DataFrame([dict(id=c["id"], src=c["src"], agg=c["agg"], label=c["label"], tau=c["tau"],
                       gate=c["gate"][0], gate_thr=c["thr"]) for c in cfg]
                 ).to_parquet(OUT / "configs.parquet", index=False)

    ship_id = "train|max|allow|t0.00|none0.00"
    got = df[ship_id].to_dict()
    dump_rank = {str(r["key"]): int(r["truth_rank"]) for r in dump["rows"] if r.get("status") == "ok"}
    bad = [(k, int(got[k]), dump_rank[k]) for k in got if int(got[k]) != dump_rank[k]]
    print("baseline reproduce", len(got) - len(bad), "/", len(got), "mismatches", bad[:10], flush=True)
    print("shipped mrr25", float(np.mean([1 / x if 1 <= x <= 25 else 0 for x in got.values()])))
    print("saved", OUT / "ranks.parquet", "wall", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()

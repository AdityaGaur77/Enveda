"""AN-SLOTS step 2: score the PubChem +/-10 ppm tier for the v66 SIM queries and apply the slot rules.

Inputs: an_slots_nb_{scen}.parquet (anchors), work/out_v66-sim{0,1,2}/rank_rows.parquet (real final list),
ext/ahmedberatozer__casmi26-pubchem-tier (pc_mass/off/smiles.npy).

Per molecule:
  * score every distinct tier structure by max_j cos_j^4 * Tanimoto(cand, anchor_j)   (the shipped cell)
  * top-1/top-2 score, gap, number of anchors agreeing on the leader
  * truth rank in the tier (canonical SMILES; metric-identity match in the top 200)
  * merge the top-5 *new* structures into the real final-25 list at a rule's output slots, and report
    the truth's final rank (metric identity, i.e. the competition key)
"""
import argparse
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
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
PPM = 10.0
_ST = {}

sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
from f47 import canonicalize_smiles_to_ik14  # noqa: E402


def _init():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    _ST["Chem"] = Chem
    _ST["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _ST["mass"] = np.load(PC / "pc_mass.npy", mmap_mode="r")
    _ST["off"] = np.load(PC / "pc_off.npy", mmap_mode="r")
    _ST["buf"] = np.load(PC / "pc_smiles.npy", mmap_mode="r")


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


def _canon(mol):
    Chem = _ST["Chem"]
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def score_task(task):
    from rdkit import DataStructs
    mid, neutral, anchors, truth_canon, truth_metric = task
    t0 = time.time()
    Chem, gen = _ST["Chem"], _ST["gen"]
    fps = []
    for w, smi in anchors:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        fps.append((float(w), gen.GetFingerprint(m)))
    if not fps:
        return dict(key=mid, n_rows=0, error="no anchors", secs=time.time() - t0)
    probe_scores = {}
    rows = _window(neutral)
    best = {}
    for smi in rows:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        canon = _canon(m)
        if canon in best:
            continue
        fp = gen.GetFingerprint(m)
        vals = [w * DataStructs.TanimotoSimilarity(fp, afp) for w, afp in fps]
        best[canon] = (max(vals), smi, vals)
    if not best:
        return dict(key=mid, n_rows=len(rows), n_cand=0, error="no candidates", secs=time.time() - t0)
    order = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))
    scores = np.array([v[0] for _, v in order])
    # anchor agreement: each anchor's argmax candidate
    vals_mat = np.array([v[2] for _, v in order])  # (n_cand, n_anchor)
    argmax = vals_mat.argmax(0)
    lead = 0
    n_agree = int(sum(1 for a in argmax if a == lead))
    truth_rank = 0
    for i, (canon, _) in enumerate(order, 1):
        if canon == truth_canon:
            truth_rank = i
            break
    truth_metric_rank = 0
    if not truth_rank and truth_metric:
        for i, (canon, (sc, smi, _)) in enumerate(order[:200], 1):
            if canonicalize_smiles_to_ik14(smi) == truth_metric:
                truth_metric_rank = i
                break
    top = [dict(smiles=v[1], score=float(v[0]), canon=k) for k, v in order[:40]]
    return dict(key=mid, n_rows=len(rows), n_cand=len(best), error="",
                top1_score=float(scores[0]), top2_score=float(scores[1]) if len(scores) > 1 else 0.0,
                gap=float(scores[0] - scores[1]) if len(scores) > 1 else float(scores[0]),
                n_agree=n_agree, n_anchor=len(fps),
                probe_scores=probe_scores,
                truth_rank=int(truth_rank), truth_metric_rank=int(truth_metric_rank),
                top=top, secs=time.time() - t0)


@lru_cache(maxsize=200000)
def _metric(smi):
    return canonicalize_smiles_to_ik14(smi)


def merge(base, new, positions):
    """Insert new[j] at 1-based output ranks positions[j]; base order otherwise; dedupe; truncate 25."""
    out, bi, ni = [], 0, 0
    pset = {p: j for j, p in enumerate(positions[:len(new)])}
    for rank in range(1, 25 + len(new) + 1):
        if rank in pset:
            out.append(("new", ni))
            ni += 1
        elif bi < len(base):
            out.append(("base", bi))
            bi += 1
        if len(out) >= 25 and ni >= len(new) and bi >= len(base):
            break
    seen, dedup = set(), []
    for kind, idx in out:
        smi = new[idx] if kind == "new" else base[idx]
        if smi in seen:
            continue
        seen.add(smi)
        dedup.append(smi)
    return dedup[:25]


@lru_cache(maxsize=200000)
def _canon_safe(smi):
    from rdkit import Chem
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return "?" + str(smi)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


RULES = {
    "base": (),
    "shipped5": (2, 4, 6, 8, 10),
    "slots3": (2, 4, 6),
    "slots2": (2, 4),
    "slots1": (2,),
    "slots7": (2, 4, 6, 8, 10, 12, 14),
    "rank1_13579": (1, 3, 5, 7, 9),
    "rank1_12468": (1, 2, 4, 6, 8),
    "rank1_12345": (1, 2, 3, 4, 5),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", default="an_slots_nb_warm.parquet")
    ap.add_argument("--out", default="an_slots_score_warm.json")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()

    st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
    st["mid"] = st.mid.astype(str)
    st["metric"] = st.smiles.map(_metric)
    truth = st.drop_duplicates("mid").set_index("mid")
    truth_canon = {m: _canon_safe(s) for m, s in truth.smiles.items()}
    truth_metric = {m: v for m, v in truth.metric.items() if isinstance(v, str)}

    rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet").assign(shard=k)
                    for k in range(3)], ignore_index=True)
    base = {}
    for mid, g in rk.groupby("mid"):
        g = g[g.final_rank <= 25].sort_values("final_rank")
        base[str(mid)] = [str(s) for s in g.smiles]
    base_rank = {str(r.mid): int(r.final_rank) for r in rk[rk.is_truth == 1].itertuples()}

    nb = pd.read_parquet(W / a.nb)
    anc = {}
    for r in nb.itertuples(index=False):
        anc.setdefault(str(r.key), []).append((float(r.modcos) ** 4, str(r.smiles), str(r.qadduct),
                                               float(r.qprec)))
    top1_cos = {str(r.key): float(r.modcos) for r in nb[nb.prank == 1].itertuples(index=False)}
    keys = [k for k in base if k in truth_metric]
    if a.limit:
        keys = keys[:a.limit]
    tasks = []
    for k in keys:
        if k not in anc:
            continue
        sign = -1.00728 if anc[k][0][2].endswith("+") else 1.00728
        neutral = anc[k][0][3] + sign
        tasks.append((k, neutral, [(w, s) for w, s, _, _ in anc[k]], truth_canon.get(k, ""),
                      truth_metric.get(k, "")))
    print("tasks", len(tasks), "/", len(keys), "workers", a.workers, flush=True)

    with Pool(a.workers, initializer=_init) as P:
        res = P.map(score_task, tasks, chunksize=2)
    got = {r["key"]: r for r in res}
    print("scored", sum(1 for r in res if not r.get("error")), "wall", round(time.time() - t0, 1), flush=True)

    rows = []
    for k in keys:
        r = got.get(k)
        if r is None or r.get("error"):
            rows.append(dict(key=k, base_rank=base_rank.get(k, 0), status=(r or {}).get("error", "no anchors"),
                             n_rows=0, n_cand=0, n_anchor=0, n_new=0, top1_cos=0.0, n_agree=0,
                             top1_score=0.0, gap=0.0, truth_rank=0, truth_rank_new=0))
            continue
        b = base[k]
        bcanon = {_canon_safe(s) for s in b}
        new = []
        for c in r["top"]:
            if len(new) >= 5:
                break
            if c["canon"] in bcanon or c["canon"] in {_canon_safe(x) for x in new}:
                continue
            new.append(c["smiles"])
        tr = r["truth_rank"] or r["truth_metric_rank"]
        # truth's rank among the new (inserted) candidates: use the tier rank minus base members above it
        truth_rank_new = 0
        if tr and tr <= 40:
            above = r["top"][:tr - 1]
            truth_rank_new = tr - sum(1 for c in above if c["canon"] in bcanon)
        elif tr:
            truth_rank_new = 0  # beyond the 5 inserted candidates; not reachable
        row = dict(key=k, base_rank=base_rank.get(k, 0), status="ok", n_rows=r["n_rows"],
                   n_cand=r["n_cand"], n_anchor=r["n_anchor"], n_new=len(new),
                   top1_cos=top1_cos.get(k, 0.0),
                   n_agree=r["n_agree"], top1_score=r["top1_score"], top2_score=r["top2_score"],
                   gap=r["gap"], truth_rank=tr, truth_rank_new=truth_rank_new)
        for name, pos in RULES.items():
            merged = merge(b, new, pos) if pos else list(b)
            pos_of_truth = 0
            for i, smi in enumerate(merged, 1):
                if _metric(smi) == truth_metric.get(k):
                    pos_of_truth = i
                    break
            row["r_" + name] = pos_of_truth
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("key")
    out = dict(nb=a.nb, n=len(df), workers=a.workers, wall_secs=time.time() - t0,
               rows=df.to_dict("records"))
    (W / a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\nstatus", df.status.value_counts().to_dict())
    print("base top1", float((df.base_rank == 1).mean()), "base MRR",
          float(np.mean(np.where(df.base_rank.between(1, 25), 1 / df.base_rank.clip(lower=1), 0))))
    print("truth rank in tier: top1", float((df.truth_rank == 1).mean()),
          "top5", float((df.truth_rank.between(1, 5)).mean()),
          "top25", float((df.truth_rank.between(1, 25)).mean()), "found", int((df.truth_rank > 0).sum()))
    for name in RULES:
        r = df["r_" + name].astype(float)
        mrr = float(np.mean(np.where(r.between(1, 25), 1 / r.clip(lower=1), 0)))
        print(f"  {name:14s} MRR@25 {mrr:.5f}  top1 {float((r == 1).mean()):.4f}  "
              f"fix1 {int(((df.base_rank != 1) & (r == 1)).sum())}  brk1 {int(((df.base_rank == 1) & (r != 1)).sum())}  "
              f"lost25 {int(((df.base_rank.between(1,25)) & (r == 0)).sum())}")
    print("confidence: cos>=.65", int((df.top1_cos >= .65).sum()),
          "gap_frac>=.5", int((df.gap >= .5 * df.top1_score.clip(lower=1e-9)).sum()),
          "agree>=4", int((df.n_agree >= 4).sum()))
    print("saved", W / a.out)


if __name__ == "__main__":
    main()

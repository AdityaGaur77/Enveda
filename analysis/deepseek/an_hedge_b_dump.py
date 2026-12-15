"""AN-HEDGE step 1 (instrument B): dump the shipped-analog merged list per SIM molecule.

Bench = an_slots.md instrument B: 307 v66-SIM molecules with the real final-25 list
(work/out_v66-sim{0,1,2}/rank_rows.parquet), the notebook's own analogue path (deployed choices,
5 anchors from an_slots_nb_warm.parquet), scored over the +/-10 ppm PubChem tier; top-5 *new*
structures merged into the real list at output ranks 2,4,6,8,10 (the shipped cell).
Identity = the frozen competition metric key (canonicalize_smiles_to_ik14).

Emits per molecule: merged25 (SMILES, shipped merge order, ranks 1..25), kinds ('base'/'new'),
truth_rank (0 if outside 25), n_new, n_anchor, top1_cos.

Run: py -3.14 -X utf8 analysis/deepseek/an_hedge_b_dump.py --out an_hedge_b_warm.json --workers 8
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


@lru_cache(maxsize=200000)
def _metric(smi):
    return canonicalize_smiles_to_ik14(smi)


def score_task(task):
    from rdkit import DataStructs
    mid, neutral, anchors = task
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
        return dict(key=mid, error="no anchors")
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
        best[canon] = (max(w * DataStructs.TanimotoSimilarity(fp, afp) for w, afp in fps), smi)
    if not best:
        return dict(key=mid, error="no candidates")
    order = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))
    return dict(key=mid, error="", n_rows=len(rows), top=[dict(smiles=v[1], score=float(v[0]), canon=k)
                                                         for k, v in order[:40]],
                secs=time.time() - t0)


def merge(base, new, positions=(2, 4, 6, 8, 10)):
    """an_slots_score.merge, carrying kinds through the dedupe: insert new[j] at 1-based
    positions[j]; base order otherwise; dedupe (raw SMILES); cap 25. Returns (smis, kinds)."""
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
    seen, smis, kinds = set(), [], []
    for kind, idx in out:
        smi = new[idx] if kind == "new" else base[idx]
        if smi in seen:
            continue
        seen.add(smi)
        smis.append(smi)
        kinds.append(kind)
    return smis[:25], kinds[:25]


@lru_cache(maxsize=200000)
def _canon_safe(smi):
    from rdkit import Chem
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return "?" + str(smi)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", default="an_slots_nb_warm.parquet")
    ap.add_argument("--out", default="an_hedge_b_warm.json")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()

    st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
    st["mid"] = st.mid.astype(str)
    st["metric"] = st.smiles.map(_metric)
    truth_metric = {m: v for m, v in st.drop_duplicates("mid").set_index("mid").metric.items()
                    if isinstance(v, str)}

    rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet").assign(shard=k)
                    for k in range(3)], ignore_index=True)
    base = {}
    for mid, g in rk.groupby("mid"):
        g = g[g.final_rank <= 25].sort_values("final_rank")
        base[str(mid)] = [str(s) for s in g.smiles]

    nb = pd.read_parquet(W / a.nb)
    anc = {}
    for r in nb.itertuples(index=False):
        anc.setdefault(str(r.key), []).append((float(r.modcos) ** 4, str(r.smiles), str(r.qadduct),
                                               float(r.qprec)))
    top1_cos = {str(r.key): float(r.modcos) for r in nb[nb.prank == 1].itertuples(index=False)}
    keys = [k for k in base if k in truth_metric]
    tasks = []
    for k in keys:
        if k not in anc:
            continue
        sign = -1.00728 if anc[k][0][2].endswith("+") else 1.00728
        neutral = anc[k][0][3] + sign
        tasks.append((k, neutral, [(w, s) for w, s, _, _ in anc[k]]))
    print("tasks", len(tasks), "/", len(keys), "workers", a.workers, flush=True)

    with Pool(a.workers, initializer=_init) as P:
        res = P.map(score_task, tasks, chunksize=2)
    got = {r["key"]: r for r in res}
    print("scored", sum(1 for r in res if not r.get("error")), "wall", round(time.time() - t0, 1), flush=True)

    rows = []
    for k in keys:
        r = got.get(k)
        if r is None or r.get("error"):
            b0 = base[k]
            tm = truth_metric.get(k)
            tr = 0
            for i, smi in enumerate(b0, 1):
                if _metric(smi) == tm:
                    tr = i
                    break
            rows.append(dict(key=k, status=(r or {}).get("error", "no anchors"), n_new=0,
                             n_anchor=0, top1_cos=0.0, merged25=b0, kinds=["base"] * len(b0),
                             ids25=[_metric(smi) for smi in b0], truth_id=tm,
                             truth_rank=tr, n_cand=0))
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
        merged, kinds = merge(b, new)
        tm = truth_metric.get(k)
        ids25 = [_metric(smi) for smi in merged]
        truth_rank = 0
        for i, smi in enumerate(merged, 1):
            if _metric(smi) == tm:
                truth_rank = i
                break
        rows.append(dict(key=k, status="ok", n_new=len(new), n_anchor=len(anc[k]),
                         top1_cos=top1_cos.get(k, 0.0), merged25=merged, kinds=kinds,
                         ids25=ids25, truth_id=tm,
                         truth_rank=truth_rank, n_cand=r["n_rows"]))
    df = pd.DataFrame(rows)
    ok = df[df.status == "ok"]
    r25 = ok.truth_rank.astype(float)
    print("n ok", len(ok), "shipped MRR@25", float(np.where(r25.between(1, 25), 1 / r25.clip(lower=1), 0).mean()),
          "top1", float((r25 == 1).mean()))
    (W / a.out).write_text(json.dumps(dict(nb=a.nb, n=len(ok), rows=df.to_dict("records")), indent=1),
                           encoding="utf-8")
    print("saved", W / a.out, "wall", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()

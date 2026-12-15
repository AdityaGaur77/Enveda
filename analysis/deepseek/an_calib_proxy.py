"""AN-CALIB step 4: proxy calibrator lists — the deployable neighbour stats.

At test time a calibrator list for a library molecule can only come from the analog cell's own
tier scan (6.01 s/task, the an_time.md-priced stage; the fused pipeline at 27-45 s/molecule does
not fit). This script builds that proxy list for every bench molecule n: the ±10 ppm PubChem
window around n's neutral mass, scored by the shipped analog formula
score(c) = sum_j modcos_j^4 * Tanimoto(c, anchor_j) over n's own 5 library anchors
(an_slots_nb_warm.parquet), ranked, and reports:
  p_r1_ok   : proxy top-1 canon == truth canon
  p_trank   : truth's rank in the proxy order (0 = outside the window)
  p_tan1t   : Tanimoto(proxy top-1, truth) -- the proxy's error kind
Reuses an_hedge_b_dump.score_task verbatim (import) so the proxy is byte-faithful to the cell.

Run: py -3.14 -X utf8 analysis/deepseek/an_calib_proxy.py --workers 8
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
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import an_hedge_b_dump as B  # noqa: E402  (score_task, _init, _window, _canon_safe, merge, _metric)

_ST = {}


def _init2():
    B._init()
    _ST["ns"] = B.notebook_nnet() if hasattr(B, "notebook_nnet") else None


def proxy_task(task):
    mid, neutral, anchors, truth_smi, truth_metric = task
    r = B.score_task((mid, neutral, anchors))
    if r.get("error"):
        return dict(key=mid, error=r["error"])
    Chem = B._ST["Chem"]
    tm = Chem.MolFromSmiles(str(truth_smi))
    if tm is None:
        return dict(key=mid, error="no truth mol")
    Chem.RemoveStereochemistry(tm)
    from rdkit.Chem import rdFingerprintGenerator
    gen = B._ST["gen"]
    tfp = gen.GetFingerprint(tm)
    order = r["top"]  # sorted desc by score, canon-deduped, up to 40
    trank = 0
    for i, c in enumerate(order, 1):
        if c["canon"] == _truth_canon(truth_smi):
            trank = i
            break
    top1 = order[0]
    m1 = Chem.MolFromSmiles(top1["smiles"])
    tan1t = None
    if m1 is not None:
        from rdkit import DataStructs
        Chem.RemoveStereochemistry(m1)
        tan1t = float(DataStructs.TanimotoSimilarity(gen.GetFingerprint(m1), tfp))
    # truth score vs top1 score: is the truth even in the scored set?
    return dict(key=mid, error="", p_r1_ok=int(top1["canon"] == _truth_canon(truth_smi)),
                p_trank=trank, p_tan1t=tan1t, p_top1=top1["smiles"],
                p_top1_score=round(float(top1["score"]), 5), n_window=r["n_rows"])


_TRUTH_CANON = {}


def _truth_canon(smi):
    v = _TRUTH_CANON.get(smi)
    if v is None:
        v = B._canon_safe(smi)
        _TRUTH_CANON[smi] = v
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="an_calib_proxy.json")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()

    st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
    st["mid"] = st.mid.astype(str)
    truth_smi = {m: s for m, s in st.drop_duplicates("mid").set_index("mid").smiles.items()}

    nb = pd.read_parquet(W / "an_slots_nb_warm.parquet")
    anc = {}
    for r in nb.itertuples(index=False):
        anc.setdefault(str(r.key), []).append((float(r.modcos) ** 4, str(r.smiles), str(r.qadduct),
                                               float(r.qprec)))
    tasks = []
    for k, items in anc.items():
        if k not in truth_smi:
            continue
        sign = -1.00728 if items[0][2].endswith("+") else 1.00728
        neutral = items[0][3] + sign
        tm = B._metric(truth_smi[k])
        if not isinstance(tm, str):
            continue
        tasks.append((k, neutral, [(w, s) for w, s, _, _ in items], truth_smi[k], tm))
    print("proxy tasks", len(tasks), flush=True)
    with Pool(a.workers, initializer=B._init) as P:
        res = P.map(proxy_task, tasks, chunksize=2)
    ok = [r for r in res if not r.get("error")]
    print("ok", len(ok), "errors", len(res) - len(ok),
          "proxy top-1 = truth:", sum(r["p_r1_ok"] for r in ok), "/", len(ok),
          "truth in proxy top-40:", sum(1 for r in ok if 0 < r["p_trank"] <= 40),
          "wall", round(time.time() - t0, 1), flush=True)
    (W / a.out).write_text(json.dumps(dict(rows=ok), indent=1), encoding="utf-8")
    print("saved", W / a.out)


if __name__ == "__main__":
    main()

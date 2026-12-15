"""AN-CALIB step 2: diagnostics + rank-1 rules on the calibrator bench.

Reads work/an_calib_b.json. Rule population = status ok (307, the shipped overlay's population).
All rules act by SWAPPING ranks 1 and 2 (rank-1 changes; wins vs losses counted explicitly:
win = truth at 2, loss = truth at 1, other rows unchanged 1/6 apart or exact 0).

Diagnostics:
  M1  error transfer    : P(q r1 wrong) by neighbour error rate (deployed-edge neighbours), vs global.
  M2  edit transfer     : on wrong neighbours, what edit (truth - r1) did the pipeline make; does the
                          query's r1->r2 pair repeat it, and is truth@2 enriched there.
  M3  feature over-trust: on wrong neighbours, which rank_rows feature preferred the truth over the
                          wrong r1; on queries where the same feature prefers r2, is truth@2 enriched.

Rules (gate fitted on the md5-parity fit half by MRR@25, applied frozen to the test half; paired
bootstrap 95 % CI, 4,000 draws; fired rows decomposed into wins / losses / ties):
  R-err    swap when neighbour error rate >= g and >= k neighbours
  R-errw   swap when cos^4-weighted neighbour error rate >= g and >= k neighbours
  R-edit   swap when e12 equals a wrong neighbour's e1t (>= m such neighbours)
  R-edit2  R-edit with the neighbour's truth at rank 2-3 only (the isomer-behind-rank-2 pattern)
  R-tan    swap when tan12 >= t and a wrong neighbour has tan1t >= t (same isomer kind)
  R-feat   swap when feature F prefers r2 and a wrong neighbour's features preferred truth over r1
  R-any    R-edit OR R-tan (union)

Run: py -3.14 -X utf8 analysis/deepseek/an_calib_diag.py
"""
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
FEATS = ("fused_score", "fused_rank", "v_rank", "e_rank", "pc_rank", "gl", "ice", "lib_max")


def half(key):
    return "fit" if int(hashlib.md5(str(key).encode()).hexdigest(), 16) % 2 == 0 else "test"


def mrr25(ranks):
    r = np.asarray(ranks, float)
    return float(np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0).mean())


def boot_paired(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = (a[idx] - b[idx]).mean(1)
    lo, hi = np.quantile(d, [0.025, 0.975])
    return float(a.mean() - b.mean()), float(lo), float(hi)


d = json.load(open(W / "an_calib_b.json", encoding="utf-8"))
rows = d["rows"]
for r in rows:
    r["half"] = half(r["key"])
by_key = {r["key"]: r for r in rows}

pop = [r for r in rows if r["status"] == "ok"]
print("rule population", len(pop), "| r1 correct", sum(1 for r in pop if r["truth_rank"] == 1),
      "| truth@2", sum(1 for r in pop if r["truth_rank"] == 2), "| truth absent", sum(1 for r in pop if r["truth_rank"] == 0))
print("half split: fit", sum(1 for r in pop if r["half"] == "fit"), "test", sum(1 for r in pop if r["half"] == "test"))

# neighbour-count distribution at the deployed threshold
print("\nedge_n distribution (deployed cos>=0.6):", Counter(min(r["edge_n"], 4) for r in pop))
print("edge_n>=1:", sum(1 for r in pop if r["edge_n"] >= 1),
      "| among them nbr_err>0:", sum(1 for r in pop if r["edge_n"] >= 1 and (r["nbr_err"] or 0) > 0))

# ---------------- M1: error transfer ----------------
print("\n===== M1 error transfer =====")
base_wrong = 1 - sum(1 for r in pop if r["truth_rank"] == 1) / len(pop)
print("global P(r1 wrong) = %.4f" % base_wrong)
groups = [("0 nbr", [r for r in pop if r["edge_n"] == 0]),
          ("1+ nbr, err=0", [r for r in pop if r["edge_n"] >= 1 and r["nbr_err"] == 0]),
          ("1+ nbr, 0<err<=0.5", [r for r in pop if r["edge_n"] >= 1 and r["nbr_err"] is not None and 0 < r["nbr_err"] <= 0.5]),
          ("1+ nbr, err>0.5", [r for r in pop if r["edge_n"] >= 1 and r["nbr_err"] is not None and r["nbr_err"] > 0.5])]
for name, g in groups:
    if not g:
        continue
    print(" %-20s n=%3d  P(r1 wrong)=%.4f  P(truth@2)=%.4f" %
          (name, len(g), 1 - sum(1 for r in g if r["truth_rank"] == 1) / len(g),
           sum(1 for r in g if r["truth_rank"] == 2) / len(g)))

# ---------------- M2: edit transfer ----------------
print("\n===== M2 edit transfer =====")
wrong_nbr_edits = Counter()
for r in rows:
    if r["status"] != "ok" or r["truth_rank"] == 1 or not r["e1t"]:
        continue
    wrong_nbr_edits[r["e1t"]] += 1
print("wrong-neighbour e1t (truth-r1) top:", wrong_nbr_edits.most_common(8))
print("wrong-neighbour truth_rank dist:", Counter(min(r["truth_rank"], 6) for r in rows
                                                  if r["status"] == "ok" and r["truth_rank"] != 1))
q_e12 = Counter(r["e12"] for r in pop if r["e12"])
print("query e12 (r2-r1) top:", q_e12.most_common(8))
match_rows = [r for r in pop if r["e12"] and any(w["wrong"] for w in [])
              ]  # placeholder replaced below

# which queries have e12 matching >=1 wrong neighbour's e1t (neighbours from the dump's nbr_e1t list)
def nbr_wrong_edits(r):
    return set(e for e, _ in (r.get("nbr_e1t") or []) if e)

fired_edit = [r for r in pop if r["e12"] and r["e12"] in nbr_wrong_edits(r)]
print("R-edit fires on", len(fired_edit), "/", len(pop))
if fired_edit:
    print("  fired: P(truth@1)=%.4f P(truth@2)=%.4f P(truth in 3-25)=%.4f P(absent)=%.4f" % (
        sum(1 for r in fired_edit if r["truth_rank"] == 1) / len(fired_edit),
        sum(1 for r in fired_edit if r["truth_rank"] == 2) / len(fired_edit),
        sum(1 for r in fired_edit if 3 <= r["truth_rank"] <= 25) / len(fired_edit),
        sum(1 for r in fired_edit if r["truth_rank"] == 0) / len(fired_edit)))

# ---------------- M3: feature over-trust ----------------
print("\n===== M3 feature over-trust (wrong neighbours: feature prefers truth over r1) =====")
feat_pref = {f: [0, 0] for f in FEATS}
for r in rows:
    if r["status"] != "ok" or r["truth_rank"] == 1 or r["truth_rank"] == 0:
        continue
    # truth is a base row in its own list at truth_rank; r1 = position 1. Feature of truth row:
    # we stored feats for r1 and r2 only; the truth's features need the list position.
    # truth at rank k -> its features are the k-th merged row's if that row is base.
    continue
# reconstruct per-molecule merged rows with features from rank_rows (feats1/feats2 cover r1/r2 only).
# Simpler: use rank_rows directly here for r1-vs-truth comparisons on wrong neighbours.
import pandas as pd
rk_all = pd.concat([pd.read_parquet(ROOT := Path(r"C:\Users\adity\Downloads\Enveda") / f"work/out_v66-sim{k}/rank_rows.parquet")
                    for k in range(3)], ignore_index=True)
rk_all = rk_all[rk_all.final_rank <= 25]
pairs = []
for r in rows:
    if r["status"] != "ok" or r["truth_rank"] == 1 or r["truth_rank"] == 0:
        continue
    g = rk_all[rk_all.mid == r["key"]]
    g1 = g[g.final_rank == 1]
    gt = g[g.is_truth == True]  # noqa: E712
    if g1.empty or gt.empty:
        continue
    a, b = g1.iloc[0], gt.iloc[0]
    pairs.append((r, a, b))
print("wrong neighbours with r1+truth feature rows:", len(pairs))
for f in FEATS:
    if f.endswith("_rank"):
        pref = sum(1 for _, a, b in pairs if a[f] < b[f])
    else:
        pref = sum(1 for _, a, b in pairs if a[f] > b[f])
    print("  %-12s prefers truth on wrong neighbours: %3d/%d = %.3f" % (f, pref, len(pairs), pref / len(pairs)))

# on queries: same feature preferring r2 (r2 must be a base row with features)
print("query side: feature prefers r2 over r1 (r2 base rows only)")
r2base = [r for r in pop if r.get("feats2") is not None and r.get("feats1") is not None]
print("  queries with r2 base row:", len(r2base))
for f in FEATS:
    if f.endswith("_rank"):
        n = sum(1 for r in r2base if r["feats2"][f] < r["feats1"][f])
    else:
        n = sum(1 for r in r2base if r["feats2"][f] > r["feats1"][f])
    sel = [r for r in r2base if (r["feats2"][f] < r["feats1"][f] if f.endswith("_rank") else r["feats2"][f] > r["feats1"][f])]
    p1 = sum(1 for r in sel if r["truth_rank"] == 1) / len(sel) if sel else float("nan")
    p2 = sum(1 for r in sel if r["truth_rank"] == 2) / len(sel) if sel else float("nan")
    print("  %-12s fires %3d   P(truth@1)=%.3f P(truth@2)=%.3f" % (f, n, p1, p2))

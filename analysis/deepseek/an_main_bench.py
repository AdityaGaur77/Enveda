"""TASK_AN_MAIN bench: N-1c lambda arms + the deployed analogue score as an extra term for ranks 1-5.

Instrument: work/out_v66-sim{0,1,2} (real 0.51x lists, SIM_DETRAIN=1) + an_main_prep.py outputs
(leak-free library neighbours: the whole shard's truth-key set is removed from the library, graph and
deltas from the shard's own test spectra).

Two bases, both leak-free and both real pipeline orders:
  * final_rank  -- the order the shipped submission actually has, i.e. the list the N-1c cell consumes at
                   inference (the v66 SIM contains no N-1c cell, so this is not its own output). PRIMARY.
  * fused_rank  -- the pre-ICE/GL order (the repo's "strong base", strongbase.md). SECONDARY.

Base = top 25 candidates of that order. The N-1c cell is applied exactly as the notebook ships it (arm D:
lib + mass, 2 steps, rank-1 lock vs the graph-only step-1 order). `lambda` is the merge weight on the
network score: z(-log rank) + lambda * z(N).

The analogue term is MS2Query's max-pool score on the same 5 leak-free library neighbours:
    A(candidate) = max_j cos_j^4 * Tanimoto(candidate, structure_j)
added as z(-log rank) + 0.35 * z(N) + mu * z(A), and separately restricted to the ranks-2-5 window.

Metric: MRR@25 (truth = the shard's is_truth row; arms only permute the 25 listed candidates). Paired
bootstrap over molecules, 4,000 draws, 95 % percentile CI. Board scale printed for reference:
0.4 * 796/897 = 0.355 board points per MRR point (budget.md).

Run: py -3.14 -X utf8 analysis/deepseek/an_main_bench.py [--base final_rank|fused_rank|both]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
SIM = ROOT / "work"
WORK = ROOT / "analysis/deepseek/work"
OUT = WORK / "anmain"
CELL = WORK / "series_cells" / "c14.py"
Q = 0.4 * 796 / 897
NBOOT = 4000
SEED = 17
LAMS = (0.2, 0.25, 0.35, 0.45, 0.5, 0.75, 1.0)
MUS = (0.05, 0.1, 0.15, 0.25, 0.5, 1.0)


def cell_ns():
    src = CELL.read_text(encoding="utf-8")
    head = src.split("# ---- notebook entry")[0]
    ns = {"__name__": "nnet_cell"}
    exec(compile(head, "<c14>", "exec"), ns)
    ns["_NNET_MIN_FREE_GB"] = 0.05
    return ns


def zscore(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def total_scores(lists, s_net, s_ana, lam, mu):
    """z(-log rank) + lam*z(N) + mu*z(A), aligned to each molecule's base candidate order."""
    out = {}
    for mid, cands in lists.items():
        n = len(cands)
        total = zscore(-np.log(np.arange(1, n + 1)))
        if lam and s_net.get(mid) is not None:
            total = total + lam * zscore(s_net[mid])
        if mu and s_ana.get(mid) is not None:
            total = total + mu * zscore(s_ana[mid])
        out[mid] = total
    return out


def order_full(lists, total):
    return {mid: [cands[int(i)] for i in np.argsort(-total[mid], kind="stable")]
            for mid, cands in lists.items()}


def order_window(ref_orders, total, lists, lo, hi):
    """Reorder only the candidates sitting at positions lo..hi (1-based) of the reference order."""
    out = {}
    for mid, order in ref_orders.items():
        base = lists[mid]
        pos_of = {c: i for i, c in enumerate(base)}
        if len(pos_of) != len(base):
            raise ValueError("duplicate candidate smiles")
        score = np.asarray(total[mid])[[pos_of[c] for c in order]]
        new = list(order)
        pos = list(range(lo - 1, min(hi, len(order))))
        keyed = sorted(pos, key=lambda i: -score[i])  # stable on the reference position
        for p, q in zip(pos, keyed):
            new[p] = order[q]
        out[mid] = new
    return out


def load_prep():
    graph_all, lib_all, structs_all, deltas_all, truth_all = {}, {}, {}, {}, {}
    for k in (0, 1, 2):
        prep = json.loads((OUT / f"sim{k}_prep.json").read_text(encoding="utf-8"))
        graph_all.update({m: [(str(nb), float(c)) for nb, c in v] for m, v in prep["graph"].items()})
        lib_all.update({m: [(str(ik), float(c), float(d), float(qp), float(lp)) for ik, c, d, qp, lp in v]
                        for m, v in prep["lib_edges"].items()})
        structs_all.update({str(ik): str(s) for ik, s in prep["structures"].items()})
        deltas_all.update({tuple(key.split("|")): tuple(v) for key, v in prep["deltas"].items()})
        truth_all.update({str(m): str(ik) for m, ik in prep["truth"].items()})
    return graph_all, lib_all, structs_all, deltas_all, truth_all


def analogue_scores(lists, lib_edges, structs, fp_cache):
    """max_j cos_j^4 * Tanimoto(candidate, structure_j) over the leak-free neighbour list (k=5)."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fp(smi):
        if smi not in fp_cache:
            m = Chem.MolFromSmiles(smi)
            fp_cache[smi] = gen.GetFingerprint(m) if m is not None else None
        return fp_cache[smi]

    out = {}
    for mid, cands in lists.items():
        edges = lib_edges.get(mid, [])
        if not edges:
            continue
        ev = [(cos ** 4, fp(structs[ik])) for ik, cos, *_ in edges if ik in structs]
        ev = [(w, f) for w, f in ev if f is not None]
        if not ev:
            continue
        vec = []
        for smi in cands:
            f = fp(smi)
            if f is None:
                vec.append(0.0)
                continue
            vec.append(max(w * DataStructs.TanimotoSimilarity(f, g) for w, g in ev))
        out[mid] = np.asarray(vec, float)
    return out


def rank_of(order, truth_smiles):
    try:
        return order.index(truth_smiles) + 1
    except ValueError:
        return 0


def mrr(ranks):
    return np.array([1.0 / r if 0 < r <= 25 else 0.0 for r in ranks])


def build_lists(base_col):
    mols = []
    for k in (0, 1, 2):
        rows = pd.read_parquet(SIM / f"out_v66-sim{k}" / "rank_rows.parquet")
        rows["mid"] = rows.mid.astype(str)
        sel = rows[rows[base_col] <= 25].sort_values(["mid", base_col])
        for mid, g in sel.groupby("mid"):
            cands = g.smiles.astype(str).tolist()
            is_tr = g.is_truth.to_numpy() == 1
            if is_tr.sum() != 1:
                continue
            mols.append(dict(shard=k, mid=mid, cands=cands, truth=cands[int(np.flatnonzero(is_tr)[0])]))
    return mols


def run_base(ns, base_col, graph_all, lib_all, structs_all, deltas_all, fp_cache):
    t0 = time.time()
    mols = build_lists(base_col)
    lists = {m["mid"]: m["cands"] for m in mols}
    mids = [m["mid"] for m in mols]
    n = len(mols)
    print(f"\n=== base {base_col}: {n} molecules  ({time.time() - t0:.0f}s)")

    base_rank = [rank_of(m["cands"], m["truth"]) for m in mols]
    base_mrr = mrr(base_rank)
    bucket = np.where(np.array(base_rank) == 0, "0",
                      np.where(np.array(base_rank) == 1, "1",
                               np.where(np.array(base_rank) <= 5, "2-5", "6-25")))
    mass25 = np.mean([1.0 / r if 0 < r <= 25 else 0.0 for r in base_rank])
    print(f"base: MRR@25 {mass25:.4f}  top1 {np.mean(np.array(base_rank) == 1):.4f}"
          f"  buckets {pd.Series(bucket).value_counts().to_dict()}")

    lock_ref = ns["rerank_lists"](lists, ns["network_scores_net"](lists, graph_all), 0.35)
    lock_cache = {0.35: lock_ref}
    s1 = ns["network_scores_net"](lists, graph_all, None, None, lib_all, structs_all, deltas_all, True)
    net_cache = {}

    def lock_at(lam):
        if lam not in lock_cache:
            lock_cache[lam] = ns["rerank_lists"](lists, ns["network_scores_net"](lists, graph_all), lam)
        return lock_cache[lam]

    def net_at(lam):
        """The cell's own arm-D score: step-1 order at this lambda, step-2 evidence from it."""
        if lam not in net_cache:
            o1 = ns["rerank_lists"](lists, s1, lam)
            net_cache[lam] = ns["network_scores_net"](lists, graph_all, None, o1, lib_all, structs_all,
                                                     deltas_all, True)
        return net_cache[lam]

    s_ana = analogue_scores(lists, lib_all, structs_all, fp_cache)
    print(f"scored: net {len(s1)}  analog {len(s_ana)}  of {n}")

    def arm_full(lam, mu=0.0):
        return ns["lock_rank1"](lock_at(lam), order_full(lists, total_scores(lists, net_at(lam), s_ana, lam, mu)))

    arms = {"N-1c lam 0.35 (shipped)": arm_full(0.35)}
    shipped = arms["N-1c lam 0.35 (shipped)"]
    for lam in [x for x in LAMS if x != 0.35]:
        arms[f"N-1c lam {lam}"] = arm_full(lam)
    for mu in MUS:
        arms[f"lam .35 + {mu}*A (full)"] = arm_full(0.35, mu)
        arms[f"lam .35 + {mu}*A (ranks 2-5)"] = order_window(
            shipped, total_scores(lists, net_at(0.35), s_ana, 0.35, mu), lists, 2, 5)
    for mu in (0.25, 0.5):
        arms[f"A only {mu} (ranks 2-5)"] = order_window(
            shipped, total_scores(lists, net_at(0.35), s_ana, 0.0, mu), lists, 2, 5)

    ranks = {name: [rank_of(o[m], mols[i]["truth"]) for i, m in enumerate(mids)] for name, o in arms.items()}
    mrrv = {name: mrr(r) for name, r in ranks.items()}

    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, n, size=(NBOOT, n))

    def ci(name, ref):
        d = mrrv[name][draws].mean(1) - mrrv[ref][draws].mean(1)
        return np.percentile(d, [2.5, 97.5])

    ref = "N-1c lam 0.35 (shipped)"
    print(f"--- arms vs the shipped lam 0.35 (base {base_col}); CI = 95 % paired bootstrap ---")
    for name in arms:
        r = np.array(ranks[name])
        lo, hi = ci(name, ref)
        tag = "*" if lo > 0 else ("-" if hi < 0 else " ")
        delta = mrrv[name].mean() - mrrv[ref].mean()
        t1 = np.mean(r == 1)
        t5 = np.mean((r >= 1) & (r <= 5))
        print(f"  {name:28s} MRR {mrrv[name].mean():.4f}  d {delta:+.4f} [{lo:+.4f},{hi:+.4f}]{tag}"
              f"  board {Q * delta:+.4f}  top1 {t1:.3f}  top5 {t5:.3f}")

    sh = np.array(ranks[ref])
    print("--- ranks 2-5 bucket: into/out vs shipped ---")
    for name in arms:
        r = np.array(ranks[name])
        into = int(np.sum((r >= 2) & (r <= 5) & ~((sh >= 2) & (sh <= 5))))
        out = int(np.sum(~((r >= 2) & (r <= 5)) & (sh >= 2) & (sh <= 5)))
        better = int(np.sum((r > 0) & (sh > 0) & (r < sh)))
        worse = int(np.sum((r > 0) & (sh > 0) & (r > sh)))
        print(f"  {name:28s} into2-5 {into:3d}  out2-5 {out:3d}  better {better:3d}  worse {worse:3d}")

    d_base = mrrv[ref].mean() - base_mrr.mean()
    lo, hi = np.percentile(mrrv[ref][draws].mean(1) - base_mrr[draws].mean(1), [2.5, 97.5])
    print(f"--- shipped lam 0.35 applied to the base list vs the base order: {d_base:+.4f} [{lo:+.4f},{hi:+.4f}]"
          f"  board {Q * d_base:+.4f}")

    return dict(base=base_col, n=n, base_mrr=float(base_mrr.mean()),
                base_buckets={k: int(v) for k, v in pd.Series(bucket).value_counts().items()},
                arms={name: dict(mrr=float(mrrv[name].mean()), ranks=list(map(int, ranks[name])))
                      for name in arms})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="both", choices=["final_rank", "fused_rank", "both"])
    a = ap.parse_args()
    t0 = time.time()
    ns = cell_ns()
    graph_all, lib_all, structs_all, deltas_all, truth_all = load_prep()
    print(f"prep loaded: graph {len(graph_all)}  lib {len(lib_all)}  structures {len(structs_all)}")
    bases = ["final_rank", "fused_rank"] if a.base == "both" else [a.base]
    out = {}
    fps = {}
    for base_col in bases:
        out[base_col] = run_base(ns, base_col, graph_all, lib_all, structs_all, deltas_all, fps)
    (OUT / "an_main_bench.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"\nwrote {OUT / 'an_main_bench.json'}  wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

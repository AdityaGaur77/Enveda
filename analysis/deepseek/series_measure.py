"""TASK_SERIES measurement: can test-set scaffold consensus lift the deep-tier truth?

Inputs
  work/series_t1/w_<key>.parquet   ranked window (top 2000 + truth) for the 33 N-1c graph nodes
  work/series_t1_meta.parquet      full window size / truth rank per node
  work/series_graph.json           23 modified-cosine edges (tau 0.6) among those 33
  big_depth_alias_keys.csv         truth SMILES for every bench key
  work/big_depth_bench.json        full-window baseline rank for all 100

Two facts drive the whole measurement:

  * only 33 of the 100 bench molecules have any graph neighbour at all, so 67 cannot move;
  * a scaffold-consensus term is *uniform inside a scaffold group*, and a uniform additive term
    does not change the order inside the group.  So the best rank a scaffold boost can give the
    truth is exactly its rank inside its own truth-scaffold group.  That number is the ceiling and
    it is measured directly.

The per-candidate variant (N-1c's own arithmetic: cos^4 x Tanimoto to the neighbour's top-k
candidates) is *not* covered by that ceiling, so it is measured too, together with its oracle
(the neighbour's true structure known exactly).

Writes work/series_measure.json, work/series_measure_per_node.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
Q = 0.4 * (796 / 897)          # board points per unit of 5-slot MRR
LAMS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
RNG = np.random.default_rng(11)
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_FP = {}


def fp(smi):
    if smi in _FP:
        return _FP[smi]
    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
    v = GEN.GetFingerprint(mol) if mol is not None else None
    _FP[smi] = v
    return v


def tanimoto_row(cands, evidence):
    """N-1c arithmetic: for every candidate, sum over (fp, weight) of weight x Tanimoto"""
    out = np.zeros(len(cands))
    for f, w in evidence:
        if f is None:
            continue
        sims = DataStructs.BulkTanimotoSimilarity(f, [c for c in cands if c is not None])
        k = 0
        for i, c in enumerate(cands):
            if c is None:
                continue
            out[i] += w * sims[k]
            k += 1
    return out


def scaffolds(smi):
    if not isinstance(smi, str) or not smi:
        return "", ""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return "", ""
    try:
        m = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        m = ""
    try:
        base = MurckoScaffold.GetScaffoldForMol(mol)
        g = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(base))
    except Exception:
        g = ""
    return m, g


def credit5(r):
    r = np.asarray(r, float)
    return np.where((r >= 1) & (r <= 5), 1.0 / (2.0 * r), 0.0)


def rank_with(keys, score, is_truth, item_truth):
    """rank (1-based) of the truth row inside the ordering given by score desc, key asc"""
    order = np.lexsort((keys, -score))
    return int(np.flatnonzero(order == item_truth)[0]) + 1


def main():
    bench = pd.DataFrame(json.loads((WORK / "big_depth_bench.json").read_text())["rows"])
    bench["key"] = bench.key.astype(str)
    base_all = dict(zip(bench.key, bench.rank_model.astype(int)))

    graph = json.loads((WORK / "series_graph.json").read_text())
    edges = graph["big_depth_edges"]
    nodes = sorted({a for a, b, w in edges} | {b for a, b, w in edges})
    nb = {}
    for a, b, w in edges:
        nb.setdefault(a, []).append((b, float(w)))
        nb.setdefault(b, []).append((a, float(w)))

    alias = pd.read_csv(ROOT / "analysis/deepseek/big_depth_alias_keys.csv", dtype=str)
    tsmi = dict(zip(alias.key.astype(str), alias.smi.astype(str)))

    win = {}
    for p in sorted((WORK / "series_t1").glob("w_*.parquet")):
        k = p.stem[2:]
        d = pd.read_parquet(p)
        d = d.sort_values(["score", "ckey"], ascending=[False, True]).reset_index(drop=True)
        win[k] = d

    rows = []
    for m in nodes:
        if m not in win:
            continue
        d = win[m]
        keys = d.ckey.to_numpy(dtype=str)
        score = d.score.to_numpy(float)
        sm = d.scaffold_m.to_numpy(dtype=str)
        sg = d.scaffold_g.to_numpy(dtype=str)
        ti = int(np.flatnonzero(d.is_truth.to_numpy(bool))[0])
        tm, tg = scaffolds(tsmi.get(m, ""))
        own_m = np.flatnonzero(sm == tm) if tm else np.array([], int)
        own_g = np.flatnonzero(sg == tg) if tg else np.array([], int)
        in_kept = bool(ti < len(d))
        rec = dict(mid=m, n_keys=int(d.base_rank.max()), kept=len(d), deg=len(nb.get(m, [])),
                   rank_base=base_all.get(m), rank_in_murcko=None, rank_in_generic=None,
                   n_murcko=None, n_generic=None, truth_scaffold=tm, truth_generic=tg)
        if len(own_m):
            rec["rank_in_murcko"] = int(np.flatnonzero(own_m == ti)[0]) + 1
            rec["n_murcko"] = int(len(own_m))
        if len(own_g):
            rec["rank_in_generic"] = int(np.flatnonzero(own_g == ti)[0]) + 1
            rec["n_generic"] = int(len(own_g))

        # neighbour top-1 candidate scaffolds (weights cos^4, mirroring the N-1c cell)
        ev_m, ev_g = {}, {}
        nb_n = 0
        margins = []
        for b, w in nb.get(m, []):
            if b not in win:
                continue
            db = win[b]
            top = db.iloc[0]
            nb_n += 1
            if len(db) > 1:
                margins.append(float(db.score.iloc[0] - db.score.iloc[1]))
            if top.scaffold_m:
                ev_m[top.scaffold_m] = ev_m.get(top.scaffold_m, 0.0) + w ** 4
            if top.scaffold_g:
                ev_g[top.scaffold_g] = ev_g.get(top.scaffold_g, 0.0) + w ** 4
        rec["margin_min"] = float(min(margins)) if margins else np.nan
        tot = sum(v for v in ev_m.values()) or 1.0
        ev_m = {k: v / tot for k, v in ev_m.items()}
        tot = sum(v for v in ev_g.values()) or 1.0
        ev_g = {k: v / tot for k, v in ev_g.items()}
        rec["nb_n"] = nb_n
        rec["nbr_top1_murcko_hits"] = int(tm in ev_m)
        rec["nbr_top1_generic_hits"] = int(tg in ev_g)

        # oracle: neighbours' *truth* scaffolds
        nbt_m = {scaffolds(tsmi.get(b, ""))[0] for b, _ in nb.get(m, [])}
        nbt_g = {scaffolds(tsmi.get(b, ""))[1] for b, _ in nb.get(m, [])}
        nbt_m.discard("")
        nbt_g.discard("")

        def boosted(cons, lam):
            v = np.asarray(cons, float)
            sd = float(v.std())
            if not len(v) or sd <= 1e-12 or lam == 0:
                return int(np.flatnonzero(np.lexsort((keys, -score)) == ti)[0]) + 1
            new = score + lam * float(score.std()) * (v - v.mean()) / sd
            return rank_with(keys, new, None, ti)

        for kind, ev, col in (("m", ev_m, sm), ("g", ev_g, sg)):
            cons = np.array([ev.get(c, 0.0) for c in col])
            for lam in LAMS:
                rec[f"boost_{kind}_{lam}"] = boosted(cons, lam)
            # binary oracle variants: own truth scaffold, and neighbours' truth scaffolds
            rec[f"self_{kind}"] = boosted((col == (tm if kind == "m" else tg)).astype(float), 1.0)
            ns = nbt_m if kind == "m" else nbt_g
            rec[f"nbt_{kind}"] = boosted(np.isin(col, list(ns)).astype(float), 1.0)

        # ---- per-candidate variant (N-1c arithmetic, not covered by the scaffold ceiling)
        cands = [fp(s) for s in d.smiles.to_numpy(dtype=str)]
        ev_a, ev_b = [], []
        for b, w in nb.get(m, []):
            if b not in win:
                continue
            top3 = win[b].head(3)
            for r, (_, row) in enumerate(top3.iterrows(), 1):
                ev_a.append((fp(row.smiles), (w ** 4) / r / max(1, nb_n)))
            ev_b.append((fp(tsmi.get(b, "")), w ** 4 / max(1, nb_n)))
        cons = tanimoto_row(cands, ev_a)
        for lam in LAMS:
            rec[f"tan_{lam}"] = boosted(cons, lam)
        rec["tan_oracle_nbr"] = boosted(tanimoto_row(cands, ev_b), 1.0)
        rows.append(rec)

    R = pd.DataFrame(rows)
    R.to_csv(WORK / "series_measure_per_node.csv", index=False)
    print("nodes measured", len(R), flush=True)

    base = np.array([base_all[k] for k in base_all], float)   # all 100
    mids_all = list(base_all)
    order = R.mid.tolist()

    def board_delta(col):
        new = base.copy()
        for i, m in enumerate(mids_all):
            if m in order:
                v = R.loc[R.mid == m, col].iloc[0]
                if pd.notna(v):
                    new[i] = float(v)
        return Q * credit5(new).mean()

    out = dict(nodes=len(R), edges=len(edges), lams=list(LAMS),
               base_board=float(Q * credit5(base).mean()),
               base_top5=int((base <= 5).sum()), base_top25=int((base <= 25).sum()),
               base_median=float(np.median(base)))
    print("baseline over all 100:", {k: round(v, 5) if isinstance(v, float) else v
                                     for k, v in out.items()}, flush=True)

    # ---- ceilings
    cel = {}
    for kind in ("murcko", "generic"):
        col = f"rank_in_{kind}"
        v = R[col].astype(float)
        cel[f"{kind}_group_median"] = float(v.median())
        cel[f"n_{kind}_group_median"] = float(R[f"n_{kind}"].median())
        cel[f"{kind}_group_le5"] = int((v <= 5).sum())
        # ceiling board: truth lands at its within-group rank
        new = base.copy()
        for i, m in enumerate(mids_all):
            if m in order:
                r = float(R.loc[R.mid == m, col].iloc[0])
                if np.isfinite(r):
                    new[i] = r
        cel[f"{kind}_ceiling_board"] = float(Q * credit5(new).mean())
        cel[f"{kind}_ceiling_delta"] = cel[f"{kind}_ceiling_board"] - out["base_board"]
        cel[f"{kind}_ceiling_top5"] = int((new <= 5).sum())
    out["ceiling"] = cel
    print("SCAFFOLD CEILING (truth ranked inside its own scaffold group):", cel, flush=True)

    # ---- realised variants
    var = {}
    for kind in ("m", "g"):
        for lam in LAMS:
            col = f"boost_{kind}_{lam}"
            var[col] = dict(board=board_delta(col), top5=int((R[col] <= 5).sum()),
                            wins=int((R[col] < R.rank_base).sum()),
                            losses=int((R[col] > R.rank_base).sum()))
        for col in (f"self_{kind}", f"nbt_{kind}"):
            var[col] = dict(board=board_delta(col), top5=int((R[col] <= 5).sum()),
                            wins=int((R[col] < R.rank_base).sum()),
                            losses=int((R[col] > R.rank_base).sum()))
    for lam in LAMS:
        col = f"tan_{lam}"
        var[col] = dict(board=board_delta(col), top5=int((R[col] <= 5).sum()),
                        wins=int((R[col] < R.rank_base).sum()),
                        losses=int((R[col] > R.rank_base).sum()))
    col = "tan_oracle_nbr"
    var[col] = dict(board=board_delta(col), top5=int((R[col] <= 5).sum()),
                    wins=int((R[col] < R.rank_base).sum()),
                    losses=int((R[col] > R.rank_base).sum()))
    out["variants"] = var
    for k, v in var.items():
        v["delta"] = v["board"] - out["base_board"]
        print(f"{k:22s} top5 {v['top5']}  wins {v['wins']:2d}  losses {v['losses']:2d}  "
              f"board {v['board']:.5f}  delta {v['delta']:+.5f}", flush=True)

    # ---- bootstrap CI on the realised and ceiling deltas (over the 100 molecules)
    def boot(col, n=3000):
        new = base.copy()
        for i, m in enumerate(mids_all):
            if m in order:
                v = R.loc[R.mid == m, col].iloc[0]
                if pd.notna(v):
                    new[i] = float(v)
        d = credit5(new) - credit5(base)
        idx = RNG.integers(0, len(base), size=(n, len(base)))
        b = Q * d[idx].mean(axis=1)
        return dict(delta=float(Q * d.mean()), lo=float(np.percentile(b, 2.5)),
                    hi=float(np.percentile(b, 97.5)))

    ci = {}
    for col in ("boost_m_1.0", "boost_m_4.0", "boost_g_1.0", "boost_g_4.0",
                "self_m", "self_g", "nbt_m", "nbt_g", "tan_1.0", "tan_4.0", "tan_oracle_nbr"):
        ci[col] = boot(col)
        print("CI", col, ci[col], flush=True)
    out["ci"] = ci

    out["neighbour_evidence"] = dict(
        nodes_with_edge=int((R.deg > 0).sum()),
        nbr_top1_murcko_hits=int(R.nbr_top1_murcko_hits.sum()),
        nbr_top1_generic_hits=int(R.nbr_top1_generic_hits.sum()),
        edges=len(edges),
        nodes_with_truth_rank_le5=int((R.rank_base.astype(float) <= 5).sum()),
        nodes_with_truth_rank_le25=int((R.rank_base.astype(float) <= 25).sum()),
    )
    print("neighbour evidence:", out["neighbour_evidence"], flush=True)
    (WORK / "series_measure.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", WORK / "series_measure.json", flush=True)


if __name__ == "__main__":
    main()

"""AN-HEDGE step 2: diagnostic + hedge arms on dumped shipped-merge lists.

Reads one or more dump JSONs from an_hedge_a_dump.py / an_hedge_b_dump.py and produces:
  1. P(rank-2 correct | rank-1 wrong) as a function of Tanimoto(r1, r2) (bucketed), plus
     P(rank-1 correct) per bucket, the ranks-2-5 group version, and the near-copy density.
  2. Hedge arms (rank 1 never changes; applied only where the analog overlay inserted
     something, n_new >= 1):
       h2first   - gate fires when tan(r1,r2) >= tau: promote the first candidate in ranks 3-10
                   with tan(c, r1) < delta to rank 2 (stable shift down).
       h2first3  - h2first, and the next different candidate to rank 3 as well.
       h2swap    - gate fires: exchange rank 2 with the first different candidate (no shift).
       h2analog  - gate fires: promote the best analog-slot candidate (output ranks 4,6,8,10 =
                   new[1..4] in analog-score order) with tan < delta to rank 2.
       g25       - gate fires: stable-reorder ranks 2-5, candidates with tan(c,r1) < delta first,
                   near-copies last (relative order preserved).
     Arms return an index order over the shipped list; the truth's rank under an arm is its
     index in that order (+1). Gates (tau, delta) are selected on the fit half (md5(key)
     parity) by MRR@25, then applied frozen to the test half. Paired bootstrap 95 % CI
     (4,000 draws) on the test half and full bench.
  3. The in-sample best gate ("oracle") is reported separately and labelled.

Identity ids: dump A rows use ik14 keys (merged25); dump B rows f47 metric keys (ids25).
Tanimoto from stereo-stripped Morgan r2/2048 fingerprints (the shipped cell's canon convention).

Run: py -3.14 -X utf8 analysis/deepseek/an_hedge_eval.py --dump an_hedge_b_warm.json --tag sim
     py -3.14 -X utf8 analysis/deepseek/an_hedge_eval.py --dump an_hedge_a_warm.json --tag a_warm
     py -3.14 -X utf8 analysis/deepseek/an_hedge_eval.py --dump an_hedge_a_cold.json --tag a_cold
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")

TAUS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
DELTAS = (0.40, 0.50, 0.60)
BUCKETS = ((0.0, 0.30), (0.30, 0.50), (0.50, 0.70), (0.70, 0.85), (0.85, 1.01))
ARMS = ("h2first", "h2first3", "h2swap", "h2analog", "g25")

_FP = {}


def fps(smiles_list):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    if "gen" not in _FP:
        RDLogger.DisableLog("rdApp.*")
        _FP["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        _FP["Chem"] = Chem
    Chem = _FP["Chem"]
    gen = _FP["gen"]
    out = {}
    for s in smiles_list:
        if s in out:
            continue
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            out[s] = None
            continue
        Chem.RemoveStereochemistry(m)
        out[s] = gen.GetFingerprint(m)
    return out


def tan(fa, fb):
    from rdkit import DataStructs
    if fa is None or fb is None:
        return None
    return DataStructs.TanimotoSimilarity(fa, fb)


def half(key):
    return "fit" if int(hashlib.md5(str(key).encode()).hexdigest(), 16) % 2 == 0 else "test"


def mrr25(ranks):
    r = np.asarray(ranks, float)
    return float(np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0).mean())


def boot_paired(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = (a[idx] - b[idx]).mean(1)
    lo, hi = np.quantile(d, [0.025, 0.975])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def apply_arm(m, name, tau, delta):
    """Return an index order (hedged list as positions into the shipped list), or None when
    the arm leaves the list unchanged (gate not fired / no valid swap-in). Rank 1 is fixed."""
    kinds, tans, n = m["kinds"], m["tans"], len(m["ids"])
    t12 = tans.get((0, 1))
    if n < 2 or t12 is None:
        return None
    if t12 < tau:
        return None

    def diff(orig_idx):
        t = tans.get((0, orig_idx))
        return t is not None and t < delta

    if name in ("h2first", "h2first3", "h2swap"):
        src = None
        for j in range(2, min(10, n)):
            if diff(j):
                src = j
                break
        if src is None:
            return None
        if name == "h2swap":
            order = list(range(n))
            order[1], order[src] = order[src], order[1]
            return order
        order = list(range(n))
        order.insert(1, order.pop(src))
        if name == "h2first":
            return order
        # h2first3: next different candidate among the remaining original ranks 3..11
        # (positions 2.. after the first promotion, orig idx order[2..])
        for p in range(2, min(12, n)):
            oi = order[p]
            if oi != src and diff(oi):
                order.insert(2, order.pop(p))
                break
        return order
    if name == "h2analog":
        for j in (3, 5, 7, 9):
            if j >= n or kinds[j] != "new":
                continue
            if diff(j):
                order = list(range(n))
                order.insert(1, order.pop(j))
                return order
        return None
    if name == "g25":
        seg = list(range(1, min(5, n)))
        diffset = [i for i in seg if diff(i)]
        copyset = [i for i in seg if not diff(i)]
        if not diffset or not copyset:
            return None
        return [0] + diffset + copyset + list(range(5, n))
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()

    out = {}
    for dump in a.dump:
        d = json.loads((W / dump).read_text(encoding="utf-8"))
        rows = [r for r in d["rows"]
                if r.get("status", "ok" if not r.get("error") else "failed") == "ok"]
        is_a = bool(rows and rows[0].get("reps"))
        pool = set()
        for r in rows:
            if is_a:
                pool.update(str(x) for x in r["reps"].values())
            else:
                pool.update(str(x) for x in r["merged25"])
        F = fps(sorted(pool))

        mols = []
        for r in rows:
            ids = [str(x) for x in (r["merged25"] if is_a else r["ids25"])]
            if is_a:
                reps = r.get("reps", {})
                tsmi = [reps.get(s) for s in r["merged25"]]
                truth_id = str(r["key"])
            else:
                tsmi = [str(x) for x in r["merged25"]]
                truth_id = r.get("truth_id")
            tans = {}
            for i in range(min(12, len(tsmi))):
                for j in range(i + 1, min(12, len(tsmi))):
                    v = tan(F.get(tsmi[i]), F.get(tsmi[j]))
                    if v is not None:
                        tans[(i, j)] = v
            mols.append(dict(key=str(r["key"]), ids=ids, kinds=r["kinds"], tans=tans,
                             truth_id=truth_id, truth=int(r["truth_rank"]), n_new=int(r["n_new"]),
                             half=half(r["key"]), tan12=tans.get((0, 1))))

        # ---------- diagnostic (all shipped lists, incl. molecules the overlay did not touch) ----
        diag = {}
        for lo, hi in BUCKETS:
            sel = [m for m in mols if m["tan12"] is not None and lo <= m["tan12"] < hi]
            key = f"{lo:.2f}-{hi:.2f}"
            if not sel:
                diag[key] = dict(n=0)
                continue
            n_r1w = sum(1 for m in sel if m["truth"] != 1)
            r2c = sum(1 for m in sel if m["truth"] != 1 and m["truth"] == 2)
            r1c = sum(1 for m in sel if m["truth"] == 1)
            g25 = sum(1 for m in sel if m["truth"] != 1 and 2 <= m["truth"] <= 5)
            copies = float(np.mean([sum(1 for j in (1, 2, 3, 4)
                                        if m["tans"].get((0, j)) is not None
                                        and m["tans"][(0, j)] >= 0.60) for m in sel]))
            diag[key] = dict(n=len(sel), r1_correct=r1c, p_r1=round(r1c / len(sel), 4),
                             n_r1w=n_r1w,
                             p_r2_given_r1w=round(r2c / n_r1w, 4) if n_r1w else None,
                             p_2to5_given_r1w=round(g25 / n_r1w, 4) if n_r1w else None,
                             mean_copies_r1_in_2to5=round(copies, 3))

        # ---------- arms ----------
        elig = [m for m in mols if m["n_new"] >= 1 and len(m["ids"]) >= 2]

        def arm_truth_rank(m, name, tau, delta):
            order = apply_arm(m, name, tau, delta)
            if order is None:
                return m["truth"], False
            pos = order.index(m["ids"].index(m["truth_id"])) + 1 if m["truth_id"] in m["ids"] else 0
            return pos, True

        def ranks_for(name, tau, delta, pop):
            return [arm_truth_rank(m, name, tau, delta)[0] for m in pop]

        ship = [m["truth"] for m in elig]
        fit = [m for m in elig if m["half"] == "fit"]
        test = [m for m in elig if m["half"] == "test"]

        def pick(pop):
            best = None
            base_mrr = mrr25([m["truth"] for m in pop])
            for name, tau, delta in itertools.product(ARMS, TAUS, DELTAS):
                dv = mrr25(ranks_for(name, tau, delta, pop)) - base_mrr
                cand = (-round(dv, 6), -tau, delta, name)
                if best is None or cand < best[0]:
                    best = (cand, name, tau, delta, dv)
            return dict(arm=best[1], tau=best[2], delta=best[3], d_fit=round(best[4], 5))

        fit_choice = pick(fit)
        oracle = pick(elig)

        res = dict(n=len(rows), n_elig=len(elig), n_fit=len(fit), n_test=len(test), diag=diag,
                   ship_mrr25=round(mrr25(ship), 5), fit_choice=fit_choice, oracle=oracle,
                   test={})
        for label, pop in (("test", test), ("full", elig)):
            r_ship = [m["truth"] for m in pop]
            r_arm = ranks_for(fit_choice["arm"], fit_choice["tau"], fit_choice["delta"], pop)
            va = [1 / x if 1 <= x <= 25 else 0 for x in r_arm]
            vb = [1 / x if 1 <= x <= 25 else 0 for x in r_ship]
            dv, lo, hi = boot_paired(va, vb)
            fired = sum(1 for m in pop
                        if apply_arm(m, fit_choice["arm"], fit_choice["tau"], fit_choice["delta"]) is not None)
            res["test"][label] = dict(arm=fit_choice["arm"], tau=fit_choice["tau"],
                                      delta=fit_choice["delta"], n=len(pop), fired=fired,
                                      mrr_ship=round(mrr25(r_ship), 5), mrr_arm=round(mrr25(r_arm), 5),
                                      d=round(dv, 5), lo=round(lo, 5), hi=round(hi, 5))
        table = {}
        for name in ARMS:
            r = ranks_for(name, fit_choice["tau"], fit_choice["delta"], elig)
            va = [1 / x if 1 <= x <= 25 else 0 for x in r]
            vb = [1 / x if 1 <= x <= 25 else 0 for x in ship]
            dv2, lo2, hi2 = boot_paired(va, vb, seed=1)
            table[name] = dict(d=round(dv2, 5), lo=round(lo2, 5), hi=round(hi2, 5),
                               fired=sum(1 for m in elig if apply_arm(m, name, fit_choice["tau"],
                                                                      fit_choice["delta"]) is not None))
        res["fullbench_at_fitted_gate"] = table
        out[dump] = res

        print(f"\n===== {dump} (n={res['n']}, eligible={res['n_elig']}, "
              f"fit={res['n_fit']}, test={res['n_test']}) =====")
        print("shipped MRR@25", res["ship_mrr25"])
        print("diagnostic P(r2 ok | r1 wrong) by tan(r1,r2):")
        for k, v in diag.items():
            print(" ", k, json.dumps(v))
        print("fit-half gate:", json.dumps(fit_choice), " oracle(full, in-sample):", json.dumps(oracle))
        for label in ("test", "full"):
            print(f" {label}: {json.dumps(res['test'][label])}")
        print(" per-arm full bench at fitted gate:", json.dumps(table))

    (W / f"an_hedge_eval_{a.tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\nsaved", W / f"an_hedge_eval_{a.tag}.json")


if __name__ == "__main__":
    main()

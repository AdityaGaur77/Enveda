"""DUALPPM v2: DUAL_MODE_MAX_PPM 3 vs 4 vs 4.5 vs 5 (vs 10) for the Stage-6c dual-mode mass sync,
measured on the leak-free isomer bench with the stage's EXACT arithmetic (a511-nist cell 25 verbatim).

Stage semantics replicated (see work/dualsync_cell_a511.py):
  consensus neutral mass per molecule: needs both [M+H]+ and [M-H]- spectra;
    nm_pos = (median(pos precursor) - 1.007276466812) * TIMSTOF_SCALE   (TIMSTOF_SCALE = 1 + 1.5e-6)
    nm_neg = (median(neg precursor) + 1.007276466812) * TIMSTOF_SCALE
    avg_nm = 0.5*(nm_pos+nm_neg), kept iff |nm_pos-nm_neg|/avg_nm <= 25 ppm
  ranks 2-25 stable partition: candidate stays in front iff cm > 0 and |cm-avg_nm|/avg_nm*1e6 <= max_ppm
  (cm = RDKit ExactMolWt; unparseable candidates keep their place, fail-open); demoted candidates are appended
  after the keepers and the list is truncated to 25; rank 1 is pinned.

Population: p514_bench2.build(25) pop-ordered lists, spectra from work/isobench/bench.json, MSG tags by truth
InChIKey-14. Proxy caveat: in production the stage runs on the pipeline's own lists.

Pre-registered gate (fixed before reading): an arm is GO iff, on NOT_TRAIN, the 95% paired-bootstrap CI lower
bound of dMRR@25 vs 3.0 ppm is > 0 AND truth-improved:truth-worsened >= 2; the clean point estimate must be
positive. (The stage never touches rank 1, so the rank-1 fix:break gate is replaced by the truth-level
improved:worsened ratio.)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = ROOT / "analysis/deepseek/work/lamleak"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "analysis" / "deepseek"))
from p514_bench2 import build  # noqa: E402

H_MASS = 1.007276466812
TIMSTOF_SCALE = 1.0 - (-1.5) * 1e-6
PPMS = [3.0, 4.0, 4.5, 5.0, 10.0]
BASE_PPM = 3.0


def dual_neutral(spectra):
    pos = [float(s["prec"]) for s in spectra if s["adduct"] == "[M+H]+"]
    neg = [float(s["prec"]) for s in spectra if s["adduct"] == "[M-H]-"]
    if not pos or not neg:
        return None
    nm_pos = (float(np.median(pos)) - H_MASS) * TIMSTOF_SCALE
    nm_neg = (float(np.median(neg)) + H_MASS) * TIMSTOF_SCALE
    avg = 0.5 * (nm_pos + nm_neg)
    if avg > 0.0 and abs(nm_pos - nm_neg) / avg * 1e6 <= 25.0:
        return avg
    return None


def partition(smis, avg, max_ppm, masses):
    leader = smis[0]
    keep, dem = [], []
    for s in smis[1:25]:
        cm = masses.get(s, 0.0)
        (keep if (cm > 0.0 and abs(cm - avg) / avg * 1e6 <= max_ppm) else dem).append(s)
    return ([leader] + keep + dem)[:25], len(dem)


def to_idx(smis, new_smis):
    pos = {}
    for i, s in enumerate(smis):
        pos.setdefault(s, []).append(i)
    return [pos[s].pop(0) for s in new_smis]   # the multiset is preserved, so this is exact


def main():
    bench = {m["mid"]: m for m in json.loads(
        (ROOT / "work/isobench/bench.json").read_text(encoding="utf-8"))}
    msg = pd.read_csv(ROOT / "ext/massspecgym/MassSpecGym.tsv", sep="\t",
                      usecols=["inchikey", "fold"], low_memory=False)
    msg["k14"] = msg.inchikey.astype(str).str[:14]
    all_keys = set(msg.k14)
    train_keys = {k for k, f in zip(msg.k14, msg.fold) if f == "train"}

    mols = build(25)
    for m in mols:
        tk = bench.get(m["mid"], {}).get("key")
        m["in_msg"] = bool(tk and tk in all_keys)
        m["in_msg_train"] = bool(tk and tk in train_keys)

    masses = {}
    for m in mols:
        for s in m["smis"]:
            if s not in masses:
                mm = Chem.MolFromSmiles(s)
                masses[s] = float(Descriptors.ExactMolWt(mm)) if mm is not None else 0.0

    dual = [m for m in mols if dual_neutral(bench[m["mid"]]["spectra"]) is not None]
    S = {"ALL dual-mode": dual,
         "NOT_TRAIN dual": [m for m in dual if not m["in_msg_train"]],
         "CLEAN dual": [m for m in dual if not m["in_msg"]]}
    print(f"bench {len(mols)} molecules | dual-mode: {len(dual)} ({100*len(dual)/len(mols):.1f}%) | "
          f"NOT_TRAIN {len(S['NOT_TRAIN dual'])} | CLEAN {len(S['CLEAN dual'])}")

    # ---- per-molecule orders (as INDEX lists into m['smis']) + partition diagnostics
    orders = {p: [] for p in PPMS}
    dem_cand = {p: 0 for p in PPMS}
    chg_at = {p: 0 for p in PPMS}
    dbg = 0
    for m in dual:
        avg = dual_neutral(bench[m["mid"]]["spectra"])
        smis = list(m["smis"])
        if dbg < 3:   # empirical probe: what does the partition actually see?
            dbg += 1
            ds = [(s, round(abs(masses.get(s, 0.0) - avg) / avg * 1e6, 2)) for s in smis[1:8]]
            print(f"  probe {m['mid']} avg {avg:.4f}: rival ppm {ds}")
        for p in PPMS:
            new, ndem = partition(smis, avg, p, masses)
            dem_cand[p] += ndem
            idx = to_idx(smis, new)
            if idx != list(range(len(smis))):
                chg_at[p] += 1
            orders[p].append(idx)
    print("demoted candidates per arm:", dem_cand, "| lists changed per arm:", chg_at)

    # ---- gate diagnostics (truth pass / rival pass per threshold)
    for tag, rows in S.items():
        tp95 = []
        rpass = {p: 0 for p in PPMS}
        rtot = 0
        for m in rows:
            if m["truth"] >= len(m["smis"]):
                continue
            avg = dual_neutral(bench[m["mid"]]["spectra"])
            tm = masses.get(m["smis"][m["truth"]], 0.0)
            if tm > 0:
                tp95.append(abs(tm - avg) / avg * 1e6)
            for i, s in enumerate(m["smis"][:25]):
                if i == m["truth"]:
                    continue
                cm = masses.get(s, 0.0)
                if cm > 0:
                    rtot += 1
                    d = abs(cm - avg) / avg * 1e6
                    for p in PPMS:
                        rpass[p] += int(d <= p)
        tp95 = np.array(tp95)
        print(f"{tag}: truth |ppm| p50 {np.percentile(tp95,50):.2f} p90 {np.percentile(tp95,90):.2f} "
              f"max {tp95.max():.1f}; truth pass 3/4/4.5/5/10: "
              f"{[round(float((tp95 <= p).mean()), 3) for p in PPMS]}; rivals n={rtot} pass: "
              + " ".join(f"{p}:{100*rpass[p]/max(rtot,1):.1f}%" for p in PPMS))

    # ---- arms
    BASE = 3.0

    def rr(order, m):
        t = m["truth"]
        return 1.0 / (order.index(t) + 1) if t in order and order.index(t) < 25 else 0.0

    res = {}
    for p in PPMS:
        rec = {}
        for tag, rows in S.items():
            tot = imp = wor = off = chg = 0.0
            for m in rows:
                o = dict(zip([mm["mid"] for mm in dual], orders[p]))[m["mid"]]
                b = dict(zip([mm["mid"] for mm in dual], orders[BASE]))[m["mid"]]
                t = m["truth"]
                tot += rr(o, m)
                ro = o.index(t) + 1 if t in o and o.index(t) < 25 else None
                rb = b.index(t) + 1 if t in b and b.index(t) < 25 else None
                if ro is not None and rb is not None:
                    imp += int(ro < rb)
                    wor += int(ro > rb)
                off += int(rb is not None and ro is None)
                chg += int(o != b)
            rec[tag] = dict(mrr=tot / len(rows), improved=int(imp), worsened=int(wor),
                            truth_off25=int(off), lists_changed=int(chg))
        res[p] = rec
    print(f"\n{'ppm':>6s} " + "  ".join(f"{t:>44s}" for t in S))
    for p in PPMS:
        cells = []
        for t in S:
            r = res[p][t]
            cells.append(f"MRR {r['mrr']:.4f} imp/wor {r['improved']}/{r['worsened']} "
                         f"off25 {r['truth_off25']} chg {r['lists_changed']}")
        print(f"{p:6.1f} " + "  ".join(cells))
    print("\n deltas vs 3.0 ppm (MRR@25):")
    for p in PPMS[1:]:
        print(f"  {p:4.1f} " + "  ".join(f"{t}: {res[p][t]['mrr'] - res[BASE][t]['mrr']:+.4f}" for t in S))

    print("\n paired bootstrap (10,000 draws), dMRR@25 vs 3.0 ppm")
    rng = np.random.default_rng(20261201)
    boot = {}
    for tag in ("NOT_TRAIN dual", "CLEAN dual"):
        rows = S[tag]
        if len(rows) < 10:
            continue
        mid_of = {mm["mid"]: k for k, mm in enumerate(dual)}
        base = np.array([rr(orders[BASE][mid_of[m["mid"]]], m) for m in rows])
        draws = rng.integers(0, len(rows), size=(10000, len(rows)))
        boot[tag] = {}
        print(f" {tag} n={len(rows)}")
        for p in PPMS[1:]:
            x = np.array([rr(orders[p][mid_of[m["mid"]]], m) for m in rows])
            d = (x[draws] - base[draws]).mean(axis=1)
            lo, hi = np.percentile(d, [2.5, 97.5])
            pp = float((d <= 0).mean())
            iw = res[p][tag]["improved"], res[p][tag]["worsened"]
            ratio = iw[0] / iw[1] if iw[1] else float("inf")
            boot[tag][p] = dict(mean=float(x.mean() - base.mean()), lo=float(lo), hi=float(hi),
                                p_le0=pp, improved=iw[0], worsened=iw[1], ratio=ratio)
            print(f"  {p:4.1f} dMRR {x.mean()-base.mean():+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  "
                  f"P(d<=0)={pp:.4f}  improved:worsened {iw[0]}:{iw[1]} = {ratio:.1f}")

    json.dump(dict(arms={str(k): v for k, v in res.items()}, boot=boot,
                   demoted=dem_cand, changed=chg_at,
                   n={t: len(r) for t, r in S.items()}, n_bench=len(mols)),
              open(ROOT / "analysis/deepseek/out_class3/dualppm_run.json", "w"), indent=1)
    print("\nwrote out_class3/dualppm_run.json")


if __name__ == "__main__":
    main()

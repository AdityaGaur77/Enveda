"""TOPN v2: rerank window 25 vs 40 (exp367's change) on the MSG-leak-controlled bench.

Arms (gl_fuse.rerank_multi, inverse base, cols [metfrag(ice stand-in), glacier] = kz's [ice, gl]):
  base        [0.5, 0.5] top_n 25 minc 2 full-cov      (the shipped kz rule; ALL deltas are vs THIS arm)
  t25g10      [0.5, 1.0] top_n 25 minc 2 full-cov      (the lambda-only arm, lam_leak's GO)
  t40         [0.5, x]   top_n 40 minc 2 full-cov      (exp367's window, runners scoring all 40)
  t40m        [0.5, x]   top_n 40 minc 2 MASKED        (the exact one-change patch: kz's runner input is
                                                          built from the top-25 groups, so ranks 26-40 enter
                                                          the window with no model scores, z = 0)
  minc1       sanity rows (rerank_multi floors min_covered at 2 -> must equal the minc2 rows exactly)

Populations: ALL / NOT_TRAIN (truth has no MSG train row; lam_leak primary) / CLEAN (truth not in MSG at all).
All deltas, fix/break rank-1 counts, entered/left-top-25 counts and paired bootstrap CIs (10k, seed 20261201)
are molecule-paired against the SHIPPED kz arm.
GO rule (fixed before reading, = lam_leak's): on NOT_TRAIN the 95% CI lower bound > 0 AND fix:break >= 2 vs the
shipped rule, clean point estimate positive - applied to the masked variants (what would actually ship).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = ROOT / "analysis/deepseek/work/lamleak"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "analysis" / "deepseek"))
sys.path.insert(0, str(ROOT / "ext" / "ahmedberatozer__casmi26-glacier"))
import gl_fuse  # noqa: E402
from lamleak_build import build, k14  # noqa: E402


def main():
    msg = pd.read_csv(ROOT / "ext/massspecgym/MassSpecGym.tsv", sep="\t",
                      usecols=["inchikey", "fold"], low_memory=False)
    msg["k14"] = msg.inchikey.astype(str).str[:14]
    all_keys = set(msg.k14)
    train_keys = {k for k, f in zip(msg.k14, msg.fold) if f == "train"}
    mols = build(40)
    print("bench molecules (topn=40):", len(mols))
    uniq = {}
    for m in mols:
        uniq[m["truth_smi"]] = None
        for s in m["smis"]:
            uniq[s] = None
    for i, s in enumerate(list(uniq)):
        uniq[s] = k14(s)
    for m in mols:
        tk = uniq.get(m["truth_smi"])
        m["truth_in_msg"] = bool(tk and tk in all_keys)
        m["truth_in_msg_train"] = bool(tk and tk in train_keys)
    (OUT / "bench40.json").write_text(json.dumps(mols), encoding="utf-8")
    clean = [m for m in mols if not m["truth_in_msg"]]
    notrain = [m for m in mols if not m["truth_in_msg_train"]]
    head = {"ALL": sum(1 for m in mols if 25 <= m["truth"] < 40),
            "NOT_TRAIN": sum(1 for m in notrain if 25 <= m["truth"] < 40),
            "CLEAN": sum(1 for m in clean if 25 <= m["truth"] < 40)}
    print(f"populations: ALL {len(mols)} | NOT_TRAIN {len(notrain)} | CLEAN {len(clean)} | 26-40 headroom {head}")

    ARMS = [
        ("base t25 minc2 [0.5,0.5]", dict(lam=(0.5, 0.5), topn=25, minc=2, mask=False)),
        ("t25  minc2 [0.5,1.0]", dict(lam=(0.5, 1.0), topn=25, minc=2, mask=False)),
        ("t40  minc2 [0.5,0.5] full", dict(lam=(0.5, 0.5), topn=40, minc=2, mask=False)),
        ("t40  minc2 [0.5,1.0] full", dict(lam=(0.5, 1.0), topn=40, minc=2, mask=False)),
        ("t40m minc2 [0.5,0.5] mask", dict(lam=(0.5, 0.5), topn=40, minc=2, mask=True)),
        ("t40m minc2 [0.5,1.0] mask", dict(lam=(0.5, 1.0), topn=40, minc=2, mask=True)),
        ("t25  minc1 [0.5,0.5]", dict(lam=(0.5, 0.5), topn=25, minc=1, mask=False)),
        ("t40  minc1 [0.5,0.5] full", dict(lam=(0.5, 0.5), topn=40, minc=1, mask=False)),
    ]
    S = {"ALL": mols, "NOT_TRAIN": notrain, "CLEAN": clean}

    def order_of(m, lam, topn, minc, mask):
        n = len(m["smis"])
        b = [1.0 / (i + 1) for i in range(n)]
        ice, gl = m["sc"]["metfrag"], m["sc"]["glacier"]
        if mask:  # the one-change patch: ranks 26-40 carry no model scores
            ice = {s: (v if i < 25 else None) for i, (s, v) in enumerate(ice.items())}
            gl = {s: (v if i < 25 else None) for i, (s, v) in enumerate(gl.items())}
        return gl_fuse.rerank_multi(m["smis"], None, b, m["fms"], [ice, gl], list(lam),
                                    top_n=min(topn, n), min_covered=minc)

    ORD = {name: {m["mid"]: order_of(m, **cfg) for m in mols} for name, cfg in ARMS}
    BASE = ARMS[0][0]

    def rr(m, name):
        o = ORD[name][m["mid"]]
        t = m["truth"]
        return 1.0 / (o.index(t) + 1) if t in o and o.index(t) < 25 else 0.0

    res = {}
    for name, cfg in ARMS:
        rec = {}
        for tag, rows in S.items():
            tot = n1 = fx = brk = ent = lft = 0.0
            for m in rows:
                o = ORD[name][m["mid"]]
                ok = ORD[BASE][m["mid"]]
                t = m["truth"]
                tot += rr(m, name)
                in1 = o[0] == t
                in1b = ok[0] == t
                n1 += int(in1)
                fx += int(in1 and not in1b)
                brk += int(not in1 and in1b)
                ent += int((t not in ok or ok.index(t) >= 25) and t in o and o.index(t) < 25)
                lft += int(ok.index(t) < 25 and (t not in o or o.index(t) >= 25))
            rec[tag] = dict(mrr=tot / len(rows), rank1=int(n1), fixed=int(fx), broken=int(brk),
                            entered25=int(ent), left25=int(lft),
                            ratio=(fx / brk if brk else None))
        res[name] = rec
    print(f"\n{'arm':28s} " + "  ".join(f"{t:>34s}" for t in S))
    for name, _ in ARMS:
        cells = []
        for t in S:
            r = res[name][t]
            cells.append(f"MRR {r['mrr']:.4f} r1 {r['rank1']:4d} +{r['fixed']}/-{r['broken']}"
                         f" in {r['entered25']}/out {r['left25']}")
        print(f"{name:28s} " + "  ".join(cells))
    print("\n deltas vs the shipped rule (MRR@25):")
    for name, _ in ARMS[1:]:
        print(f"  {name:28s} " + "  ".join(f"{t}: {res[name][t]['mrr'] - res[BASE][t]['mrr']:+.4f}"
                                           for t in S))

    print("\n paired bootstrap (10,000 draws), dMRR@25 vs the SHIPPED kz arm")
    rng = np.random.default_rng(20261201)
    boot = {}
    for tag in ("NOT_TRAIN", "CLEAN"):
        rows = S[tag]
        draws = rng.integers(0, len(rows), size=(10000, len(rows)))
        base = np.array([rr(m, BASE) for m in rows])
        boot[tag] = {}
        print(f" {tag} n={len(rows)}")
        for name, _ in ARMS[1:]:
            x = np.array([rr(m, name) for m in rows])
            d = (x[draws] - base[draws]).mean(axis=1)
            lo, hi = np.percentile(d, [2.5, 97.5])
            p = float((d <= 0).mean())
            fx, brk = res[name][tag]["fixed"], res[name][tag]["broken"]
            ratio = fx / brk if brk else float("inf")
            boot[tag][name] = dict(mean=float(x.mean() - base.mean()), lo=float(lo), hi=float(hi),
                                   p_le0=p, fixed=fx, broken=brk, ratio=ratio)
            print(f"  {name:28s} dMRR {x.mean()-base.mean():+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  "
                  f"P(d<=0)={p:.4f}  fix:break {fx}:{brk} = {ratio:.1f}")

    json.dump(dict(arms=res, boot=boot, headroom=head,
                   n=dict(ALL=len(mols), NOT_TRAIN=len(notrain), CLEAN=len(clean))),
              open(ROOT / "analysis/deepseek/out_class3/topn_run.json", "w"), indent=1)
    print("\nwrote out_class3/topn_run.json")


if __name__ == "__main__":
    main()

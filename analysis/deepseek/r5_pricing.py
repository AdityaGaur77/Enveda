"""Board pricing for R5-deep.

We keep the leader at rank 1, insert the top-k fused candidates at output ranks 2..k+1 and push
the shipped 25 down. One MRR point = one board point (budget.md).

  gain = 0.388 * rho_k * mean(1/(r+1) | hit)      absent bucket, rescued at fused output rank r+1
  loss = 0.612 * displacement(k)                  present bucket pushed down (SIM rank histogram)

rho_k = P(fused rank <= k | truth in the scored pool), measured on the depth-D subset. The same
rho is applied to the hidden absent bucket, which is an assumption: big_depth measured ~0.10
top-25 for class-3 truths with the older scorer, so that value is printed as a second bracket.

Runtime uses the measured machine throughput of the four-scorer fusion (16 threads).

Usage: python analysis/deepseek/r5_pricing.py --analysis r5_analysis_300_deepall.json
"""
import argparse, json
import numpy as np
import pandas as pd

WORK = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work"

HIST = {1: 377, 2: 195, 3: 67, 4: 22, 5: 5, 6: 9, 7: 4, 8: 1, 11: 2, 12: 3, 14: 1, 17: 1, 20: 1, 21: 1, 25: 1}
PRESENT = 0.612
ABSENT = 0.388


def displacement_loss(k):
    tot = sum(HIST.values())
    loss = 0.0
    for r, c in HIST.items():
        shift = sum(1 for s in range(2, k + 2) if s <= r)
        if shift:
            after = 1.0 / (r + shift) if (r + shift) <= 25 else 0.0
            loss += (c / tot) * (1.0 / r - after)
    return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="r5_analysis_300_deepall.json")
    ap.add_argument("--rates", default="")
    a = ap.parse_args()
    A = json.load(open(WORK + "/" + a.analysis))
    dep = A["depth"]
    ranks = [q["rank_fused"] for q in A["per_q"]]
    pres = [r for r in ranks if r is not None]
    tau = len(pres) / len(ranks)
    print("depth", dep, "queries", len(ranks), "truth in pool", len(pres), "(%.3f)" % tau)
    rows = []
    for k in range(0, 25):
        hits = [r for r in pres if r <= k]
        rho = len(hits) / len(pres) if pres else 0.0
        mr = float(np.mean([1.0 / (r + 1) for r in hits])) if hits else 0.0
        gain = ABSENT * rho * mr
        loss = PRESENT * displacement_loss(k)
        rows.append((k, rho, mr, gain, loss, gain - loss,
                     ABSENT * 0.10 * mr - loss))
    print(" k  rho_k  1/(r+1)  gain     loss      net    net@rho=0.10(class-3)")
    for r in rows:
        print("%2d  %.3f   %.3f   %+.4f  %+.4f  %+.4f   %+.4f" % r)
    best = max(rows, key=lambda r: r[5])
    print("best k=%d net %+.4f (gain %+.4f, loss %+.4f); class-3 bracket %+.4f" % (
        best[0], best[5], best[3], best[4], best[6]))

    # machine throughput from the depth-300 run
    S = pd.read_pickle(WORK + "/r5_scores_300.pkl")
    T = pd.DataFrame(S["meta"]["timings"].values())
    rate = float(T.n.sum()) / float(S["meta"]["wall"])
    print("machine throughput %.2f candidates/s (16 threads)" % rate)
    run = {}
    for d in (100, 300, 1000):
        h = 400 * d / rate / 3600.0
        run[d] = h
        print("depth %4d: 400 molecules -> %.2f h (%s 9 h)" % (d, h, "under" if h < 9 else "OVER"))
    out = dict(depth=dep, tau=tau, curve=[dict(k=int(k), rho=float(rho), mean_recip=float(mr),
                                               gain=float(g), loss=float(l), net=float(n),
                                               net_class3=float(n3)) for k, rho, mr, g, l, n, n3 in rows],
               best=dict(k=int(best[0]), net=float(best[5]), gain=float(best[3]), loss=float(best[4])),
               hours_400=run, rate=rate)
    json.dump(out, open(WORK + ("/r5_pricing_%d.json" % dep), "w"), indent=1)


if __name__ == "__main__":
    main()

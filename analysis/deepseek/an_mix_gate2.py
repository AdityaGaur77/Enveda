"""AN-MIX step 4: honest gate test.

The fit and test halves each carry about half the mass, so a test-half delta must be compared
with the ungated plan on the same half, not with the full-panel number.

Also prints the per-quintile cost and gain as *sums* (they add up to the panel totals).
"""
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
W = HERE / "work"
SHARES = {"rank1": 0.440, "r2_5": 0.085, "r6_25": 0.033, "absent": 0.388}
S_TOT = sum(SHARES.values())
W_ABS = SHARES["absent"] / S_TOT
POS = (2, 4, 6, 8, 10)


def bucket(r):
    return "rank1" if r == 1 else ("r2_5" if r <= 5 else "r6_25")


def load_present():
    df = pd.DataFrame(json.load(open(W / "an_mix_present_plans.json"))["rows"])
    df = df[df.base_rank >= 1].reset_index(drop=True)
    df["bucket"] = df.base_rank.map(bucket)
    n_b = df.bucket.value_counts().to_dict()
    df["w"] = df.bucket.map(lambda b: SHARES[b] / n_b[b]) / S_TOT
    df["v_base"] = 1.0 / df.base_rank
    for c in [c for c in df.columns if c.startswith("r_")]:
        r = df[c].astype(float)
        df[c] = np.where(r >= 1, 1.0 / r, 0.0)
    return df


def load_absent(kind):
    f = {"warm": "analog_deployed_w4.json", "cold": "an_cold_enveda.json"}[kind]
    return pd.DataFrame(json.load(open(W / f))["rows"])


def avalue(ab, pos):
    ra = ab.rank_amax.fillna(0).astype(int).values
    live = ab.n_analog.fillna(0).astype(int).values > 0
    v = np.zeros(len(ab))
    for j in range(1, len(pos) + 1):
        v[live & (ra == j)] = 1.0 / pos[j - 1]
    return v


def salt(k):
    return zlib.crc32(str(k).encode()) % 2


def main():
    pres = load_present()
    warm, cold = load_absent("warm"), load_absent("cold")
    vp = pres["r_shipped5"].values
    vb = pres.v_base.values
    psalt = pres.key.map(salt).values
    ps = pres.n_cand.values.astype(float)

    out = []
    for mode, ab in (("warm", warm), ("cold", cold)):
        va = avalue(ab, POS)
        wwa = W_ABS / len(ab)
        asz = ab.n_unique.values.astype(float)
        asalt = ab.key.map(salt).values
        for half in (0, 1):
            sel_p, sel_a = psalt == half, asalt == half
            # ungated reference on this half
            ung = (float(np.sum(pres.w.values[sel_p] * (vp[sel_p] - vb[sel_p])))
                   + wwa * float(va[sel_a].sum()))
            rec = dict(mode=mode, half=half, ungated_half=ung, n_pres=int(sel_p.sum()),
                       n_abs=int(sel_a.sum()))
            # thresholds fitted on the other half
            fit_p, fit_a = psalt != half, asalt != half
            best = None
            for direction in ("big", "small"):
                for q in (0.2, 0.35, 0.5, 0.65, 0.8):
                    tp = np.quantile(ps[fit_p], q)
                    ta = np.quantile(asz[fit_a], q)
                    fp = ps <= tp if direction == "small" else ps >= tp
                    fa = asz <= ta if direction == "small" else asz >= ta
                    d_fit = (float(np.sum(pres.w.values[fit_p] * (np.where(fp[fit_p], vp[fit_p], vb[fit_p]) - vb[fit_p])))
                             + wwa * float(np.where(fa[fit_a], va[fit_a], 0).sum()))
                    # test on `half` with the frozen rule
                    d_te = (float(np.sum(pres.w.values[sel_p] * (np.where(fp[sel_p], vp[sel_p], vb[sel_p]) - vb[sel_p])))
                            + wwa * float(np.where(fa[sel_a], va[sel_a], 0).sum()))
                    if best is None or d_fit > best[0]:
                        best = (d_fit, direction, q, tp, ta, d_te, float(fp.mean()), float(fa.mean()))
            _, direction, q, tp, ta, d_te, fire_p, fire_a = best
            rec.update(direction=direction, q=q, thr_p=tp, thr_a=ta, fire_p=fire_p, fire_a=fire_a,
                       test=d_te, ratio=d_te / ung if ung else np.nan)
            out.append(rec)
    g = pd.DataFrame(out)
    print(g.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

    # oracle ceiling on the full panel
    cost = float(np.sum(pres.w.values * (vp - vb)))
    gain_w = W_ABS * float(np.mean(avalue(warm, POS)))
    gain_c = W_ABS * float(np.mean(avalue(cold, POS)))
    print("\nfull panel: present cost %+.4f  warm gain %+.4f  cold gain %+.4f" %
          (cost, gain_w, gain_c))
    print("oracle gate (fire only on absent rows): warm %+.4f cold %+.4f" % (gain_w, gain_c))
    print("ungated warm %+.4f cold %+.4f" % (cost + gain_w, cost + gain_c))
    print("gate ceiling warm %+.4f cold %+.4f" % (gain_w - (cost + gain_w), gain_c - (cost + gain_c)))

    # quintile sums (add up to the panel totals)
    print("\nquintiles, shipped5, sums in board units:")
    pq = pd.qcut(pres.n_cand, 5, labels=False, duplicates="drop")
    for b in range(5):
        m = pq == b
        c = float(np.sum(pres.w.values[m] * (vp[m] - vb[m])))
        print("  present q%d n=%3d size %6.0f..%6.0f cost %+.5f" %
              (b + 1, m.sum(), pres.n_cand[m].min(), pres.n_cand[m].max(), c))
    for mode, ab in (("warm", warm), ("cold", cold)):
        va = avalue(ab, POS)
        wwa = W_ABS / len(ab)
        aq = pd.qcut(ab.n_unique, 5, labels=False, duplicates="drop")
        tot = 0.0
        for b in range(5):
            m = aq == b
            g_ = wwa * float(va[m].sum())
            tot += g_
            print("  %s q%d n=%3d size %6.0f..%6.0f gain %+.5f" %
                  (mode, b + 1, m.sum(), ab.n_unique[m].min(), ab.n_unique[m].max(), g_))
        print("  %s total %+.5f" % (mode, tot))

    (W / "an_mix_gate2.json").write_text(json.dumps(dict(gate=g.to_dict("records"),
                                                        cost=cost, gain_warm=gain_w,
                                                        gain_cold=gain_c), indent=2, default=float),
                                         encoding="utf-8")

    # ---------------- the gate as asked: P(truth absent | list features), half-split
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    print("\nP(truth absent | list features), half-split:")
    for mode, ab in (("warm", warm), ("cold", cold)):
        va = avalue(ab, POS)
        wwa = W_ABS / len(ab)
        Xp = np.column_stack([np.log1p(pres.n_rows.values), np.log1p(pres.n_cand.values)])
        Xa = np.column_stack([np.log1p(ab.n_rows.values), np.log1p(ab.n_unique.values)])
        yp = np.zeros(len(pres))
        ya = np.ones(len(ab))
        X = np.vstack([Xp, Xa])
        y = np.concatenate([yp, ya])
        for half in (0, 1):
            tr = np.concatenate([psalt != half, asalt != half])
            te = np.concatenate([psalt == half, asalt == half])
            lr = LogisticRegression(max_iter=3000).fit(X[tr], y[tr])
            p = lr.predict_proba(X)[:, 1]
            auc = float(roc_auc_score(y[te], p[te]))
            # ungated reference on this half
            ung = (float(np.sum(pres.w.values[psalt == half] * (vp[psalt == half] - vb[psalt == half])))
                   + wwa * float(va[asalt == half].sum()))
            # pick the threshold on the fit half
            best = None
            for t in (0.3, 0.4, 0.5, 0.6, 0.7):
                fire_p = p[:len(pres)] >= t
                fire_a = p[len(pres):] >= t
                d_fit = (float(np.sum(pres.w.values[(psalt != half)] *
                                      (np.where(fire_p[(psalt != half)], vp[(psalt != half)], vb[(psalt != half)])
                                       - vb[(psalt != half)])))
                         + wwa * float(np.where(fire_a[(asalt != half)], va[(asalt != half)], 0).sum()))
                d_te = (float(np.sum(pres.w.values[psalt == half] *
                                     (np.where(fire_p[psalt == half], vp[psalt == half], vb[psalt == half])
                                      - vb[psalt == half])))
                        + wwa * float(np.where(fire_a[asalt == half], va[asalt == half], 0).sum()))
                if best is None or d_fit > best[0]:
                    best = (d_fit, t, d_te, float(fire_p.mean()), float(fire_a.mean()))
            _, t, d_te, fp, fa = best
            print("  %-4s split %d->%d  AUC %.3f  fire p %.2f / a %.2f  ungated %+.4f  gated %+.4f  retained %.0f%%" %
                  (mode, half, 1 - half, auc, fp, fa, ung, d_te, 100 * d_te / ung if ung else np.nan))


if __name__ == "__main__":
    main()

"""AN-MIX step 2b: the final mixture bench.

Primary absent panel = warm and cold class-3 rows at equal weight (the task's spec).
Sensitivities: warm only, cold only, colder, and the probe-consistency cap.

Writes work/an_mix_final.json and work/an_mix_final.txt.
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
BOARD = 0.514
PROBE = 0.481

PLANS = {
    "shipped5": (2, 4, 6, 8, 10),
    "p3_57911": (3, 5, 7, 9, 11),
    "deep6_10": (6, 7, 8, 9, 10),
    "deep11_15": (11, 12, 13, 14, 15),
    "one2": (2,),
    "two_2_6789": (2, 6, 7, 8, 9),
    "two_2_78910": (2, 7, 8, 9, 10),
    "two_2_891011": (2, 8, 9, 10, 11),
    "two_2_10111213": (2, 10, 11, 12, 13),
    "two_2_12131415": (2, 12, 13, 14, 15),
    "two_2_4": (2, 4),
    "three_2_4_6": (2, 4, 6),
    "p3_6789": (3, 6, 7, 8, 9),
    "p3_78910": (3, 7, 8, 9, 10),
    "p4_891011": (4, 8, 9, 10, 11),
    "five_2_6": (2, 3, 4, 5, 6),
    "mid_4_8": (4, 5, 6, 7, 8),
    "one6": (6,),
    "two_2_6": (2, 6),
    "spread_2_5_8_11_14": (2, 5, 8, 11, 14),
    "deep_7_11": (7, 8, 9, 10, 11),
}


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
        df[c] = np.where(r >= 1, 1.0 / r.clip(lower=1), 0.0)
    return df, n_b


def load_absent(kind):
    f = {"warm": "analog_deployed_w4.json", "cold": "an_cold_enveda.json",
         "colder": "an_cold2.json"}[kind]
    return pd.DataFrame(json.load(open(W / f))["rows"])


def avalue(ab, pos):
    ra = ab.rank_amax.fillna(0).astype(int).values
    live = ab.n_analog.fillna(0).astype(int).values > 0
    v = np.zeros(len(ab))
    for j in range(1, len(pos) + 1):
        m = live & (ra == j)
        v[m] = 1.0 / pos[j - 1]
    return v


def main():
    pres, n_b = load_present()
    warm, cold, colder = load_absent("warm"), load_absent("cold"), load_absent("colder")
    w_abs = SHARES["absent"] / S_TOT
    n_abs = len(warm) + len(cold)
    wa_pair = np.concatenate([np.full(len(warm), 0.5 * w_abs / len(warm)),
                              np.full(len(cold), 0.5 * w_abs / len(cold))])

    def mix(name, pos, mode="pair"):
        vp = pres["r_" + name].values
        if mode == "pair":
            va = np.concatenate([avalue(warm, pos), avalue(cold, pos)])
            wa = wa_pair
        else:
            ab = {"warm": warm, "cold": cold, "colder": colder}[mode]
            va, wa = avalue(ab, pos), np.full(len(ab), w_abs / len(ab))
        v = np.concatenate([vp, va])
        vb = np.concatenate([pres.v_base.values, np.zeros(len(va))])
        w = np.concatenate([pres.w.values, wa])
        return v, vb, w

    # ---------------- table over plans
    rows = []
    for name, pos in PLANS.items():
        r = {"plan": name, "pos": "/".join(map(str, pos))}
        for mode in ("pair", "warm", "cold", "colder"):
            v, vb, w = mix(name, pos, mode)
            r[mode] = float(np.sum(w * (v - vb)))
        v, vb, w = mix(name, pos, "cold")
        r["cost"] = float(np.sum(w[:len(pres)] * (v[:len(pres)] - vb[:len(pres)])))
        r["gain_cold"] = float(np.sum(w[len(pres):] * v[len(pres):]))
        r["gain_warm"] = float(np.sum(mix(name, pos, "warm")[2][len(pres):] *
                                     mix(name, pos, "warm")[0][len(pres):]))
        rows.append(r)
    tab = pd.DataFrame(rows)

    # ---------------- bootstrap on the pair panel
    rng = np.random.default_rng(20261203)
    nb = {b: int((pres.bucket == b).sum()) for b in ("rank1", "r2_5", "r6_25")}
    idx = {b: pres.index[pres.bucket == b].values for b in nb}
    wb = {b: SHARES[b] / S_TOT / nb[b] for b in nb}
    wa_w = 0.5 * w_abs / len(warm)
    wa_c = 0.5 * w_abs / len(cold)
    plans = list(PLANS)
    B = 5000
    draw = {p: np.empty(B) for p in plans}
    draw_w = {p: np.empty(B) for p in plans}
    draw_c = {p: np.empty(B) for p in plans}
    Vb = pres.v_base.values
    for t in range(B):
        ip = np.concatenate([rng.choice(idx[b], nb[b], replace=True) for b in nb])
        wp = np.concatenate([np.full(nb[b], wb[b]) for b in nb])
        iw = rng.integers(0, len(warm), len(warm))
        ic = rng.integers(0, len(cold), len(cold))
        for p in plans:
            Vp = pres["r_" + p].values[ip]
            dw = wa_w * avalue(warm, PLANS[p])[iw].sum()
            dc = wa_c * avalue(cold, PLANS[p])[ic].sum()
            draw[p][t] = float(np.sum(wp * (Vp - Vb[ip]))) + dw + dc
            draw_w[p][t] = float(np.sum(wp * (Vp - Vb[ip]))) + 2 * dw
            draw_c[p][t] = float(np.sum(wp * (Vp - Vb[ip]))) + 2 * dc
    for p in plans:
        tab.loc[tab.plan == p, "lo"] = np.quantile(draw[p], .025)
        tab.loc[tab.plan == p, "hi"] = np.quantile(draw[p], .975)
        tab.loc[tab.plan == p, "p0"] = np.mean(draw[p] <= 0)
        tab.loc[tab.plan == p, "lo_warm"] = np.quantile(draw_w[p], .025)
        tab.loc[tab.plan == p, "hi_warm"] = np.quantile(draw_w[p], .975)
        tab.loc[tab.plan == p, "lo_cold"] = np.quantile(draw_c[p], .025)
        tab.loc[tab.plan == p, "hi_cold"] = np.quantile(draw_c[p], .975)
        d = draw[p] - draw["shipped5"]
        tab.loc[tab.plan == p, "vs_lo"] = np.quantile(d, .025)
        tab.loc[tab.plan == p, "vs_hi"] = np.quantile(d, .975)
        tab.loc[tab.plan == p, "vs_p0"] = np.mean(d <= 0)

    order = ["shipped5", "p3_57911", "deep6_10", "deep11_15", "one2", "two_2_6789",
             "two_2_78910", "two_2_891011", "two_2_10111213", "two_2_12131415", "two_2_4",
             "three_2_4_6", "p3_6789", "p3_78910", "p4_891011", "five_2_6", "mid_4_8",
             "one6", "two_2_6", "spread_2_5_8_11_14", "deep_7_11"]
    tab = tab.set_index("plan").loc[order].reset_index()

    # ---------------- inflow + probe cap
    inf = []
    for name, pos in PLANS.items():
        for mode in ("warm", "cold", "pair"):
            ab = warm if mode == "warm" else cold
            ra = ab.rank_amax.fillna(0).astype(int).values
            live = ab.n_analog.fillna(0).astype(int).values > 0
            f25 = f625 = 0.0
            for j in range(1, len(pos) + 1):
                m = live & (ra == j)
                if pos[j - 1] <= 5:
                    f25 += w_abs * m.mean()
                else:
                    f625 += w_abs * m.mean()
            if mode == "pair":
                continue
            caps = [1.0]
            if f25 > 0:
                caps.append((SHARES["r2_5"] / S_TOT) / f25)
            if f625 > 0:
                caps.append((SHARES["r6_25"] / S_TOT) / f625)
            inf.append(dict(plan=name, lib=mode, in_2_5=f25, in_6_25=f625, cap_f=min(caps)))
    inf = pd.DataFrame(inf)

    # ---------------- break-even absent rate
    be = []
    for name, pos in PLANS.items():
        cost_p = -tab.loc[tab.plan == name, "cost"].iloc[0] / (1 - w_abs)
        v, _, w = mix(name, pos, "pair")
        v = v[len(pres):]
        g = float(np.mean(v))
        be.append(dict(plan=name, cost_per_present=cost_p, gain_per_absent=g,
                       breakeven_absent=cost_p / (cost_p + g)))
    be = pd.DataFrame(be)

    # ---------------- salt for the half-split below (the gate itself lives in an_mix_gate2.py)
    def salt(k):
        return zlib.crc32(str(k).encode()) % 2
    ps = pres.n_cand.values.astype(float)
    psalt = pres.key.map(salt).values

    # ---------------- present-only logistic
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    feats = ["top1_score", "gap", "n_cand", "n_agree", "top1_cos", "n_rows"]
    X = pres[feats].fillna(0).values
    y = (pres.base_rank.values == 1).astype(int)
    lr = LogisticRegression(max_iter=3000).fit(X[psalt == 0], y[psalt == 0])
    pr = lr.predict_proba(X[psalt == 1])[:, 1]
    auc = float(roc_auc_score(y[psalt == 1], pr))

    # ---------------- print / save
    lines = []
    def P(s=""):
        print(s)
        lines.append(s)

    P("present n=%d buckets=%s" % (len(pres), n_b))
    P("weighted base (no insert) %.5f   board %.3f" % (float(np.sum(pres.w * Vb)), BOARD))
    P("")
    P("plan                     pos              pair     lo     hi  p0   warm    cold   colder   cost   vs_lo  vs_hi")
    for r in tab.itertuples():
        P("%-22s %-16s %+.4f %+.4f %+.4f %.3f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f" % (
            r.plan, r.pos, r.pair, r.lo, r.hi, r.p0, r.warm, r.cold, r.colder, r.cost, r.vs_lo, r.vs_hi))
    P("")
    P("probe anchor 0.481")
    P("")
    P("inflow (warm/cold) vs measured 2-5 %.3f and 6-25 %.3f:" % (
        SHARES["r2_5"] / S_TOT, SHARES["r6_25"] / S_TOT))
    for r in inf[inf.plan.isin(["shipped5", "p3_57911", "deep6_10", "one2", "two_2_6789",
                               "three_2_4_6"])].itertuples():
        P("  %-14s %-5s in2_5 %.4f in6_25 %.4f cap %.3f" % (r.plan, r.lib, r.in_2_5, r.in_6_25, r.cap_f))
    P("")
    P("break-even absent rate (board = %.3f):" % (w_abs))
    for r in be.itertuples():
        P("  %-22s cost/present %+.4f gain/absent %+.4f  break-even %.3f" % (
            r.plan, r.cost_per_present, r.gain_per_absent, r.breakeven_absent))
    P("")
    P("window quintiles: see an_mix_gate2.py (sums per fifth)")
    P("")
    P("present-only P(rank1) logistic test AUC %.3f" % auc)

    (W / "an_mix_final.txt").write_text("\n".join(lines), encoding="utf-8")
    out = dict(shares=SHARES, s_tot=S_TOT, board=BOARD, n_present=len(pres), buckets=n_b,
               base_weighted=float(np.sum(pres.w * Vb)), table=tab.to_dict("records"),
               inflow=inf.to_dict("records"), breakeven=be.to_dict("records"),
               auc=auc)
    (W / "an_mix_final.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print("\nsaved", W / "an_mix_final.txt")


if __name__ == "__main__":
    main()

"""AN-MIX step 3: paired CIs vs shipped5 per library, and the probe-capped point estimates.

Reads the panels directly; does not redo the 21-plan bootstrap.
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
BOARD = 0.514

PLANS = {
    "shipped5": (2, 4, 6, 8, 10),
    "p3_57911": (3, 5, 7, 9, 11),
    "deep6_10": (6, 7, 8, 9, 10),
    "one2": (2,),
    "two_2_6789": (2, 6, 7, 8, 9),
    "spread_2_5_8_11_14": (2, 5, 8, 11, 14),
    "three_2_4_6": (2, 4, 6),
    "p4_891011": (4, 8, 9, 10, 11),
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
        df[c] = np.where(r >= 1, 1.0 / r, 0.0)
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
        v[live & (ra == j)] = 1.0 / pos[j - 1]
    return v


def inflow(ab, pos):
    """Share of ALL queries the plan would place into 2-5 and into 6-25."""
    ra = ab.rank_amax.fillna(0).astype(int).values
    live = ab.n_analog.fillna(0).astype(int).values > 0
    f25 = f625 = 0.0
    for j in range(1, len(pos) + 1):
        m = live & (ra == j)
        if pos[j - 1] <= 5:
            f25 += W_ABS * m.mean()
        else:
            f625 += W_ABS * m.mean()
    return f25, f625


def main():
    pres, n_b = load_present()
    warm, cold, colder = load_absent("warm"), load_absent("cold"), load_absent("colder")
    Vb = pres.v_base.values
    names = list(PLANS)

    # ---- bootstrap, paired against shipped5, for each library and for warm+cold equal weight
    rng = np.random.default_rng(7)
    nb = {b: int((pres.bucket == b).sum()) for b in ("rank1", "r2_5", "r6_25")}
    idx = {b: pres.index[pres.bucket == b].values for b in nb}
    wb = {b: SHARES[b] / S_TOT / nb[b] for b in nb}
    B = 4000
    libs = ("pair", "warm", "cold")
    draw = {L: {p: np.empty(B) for p in names} for L in libs}
    wa_w = 0.5 * W_ABS / len(warm)
    wa_c = 0.5 * W_ABS / len(cold)
    Vb_pres = Vb
    def capf(pos):
        f25 = 0.5 * (inflow(warm, pos)[0] + inflow(cold, pos)[0])
        f625 = 0.5 * (inflow(warm, pos)[1] + inflow(cold, pos)[1])
        return min([1.0] + [(SHARES["r2_5"] / S_TOT) / f25 if f25 > 0 else 1.0,
                            (SHARES["r6_25"] / S_TOT) / f625 if f625 > 0 else 1.0])

    fcap = {p: capf(PLANS[p]) for p in names}
    draw_cap = {p: np.empty(B) for p in names}

    for t in range(B):
        ip = np.concatenate([rng.choice(idx[b], nb[b], replace=True) for b in nb])
        wp = np.concatenate([np.full(nb[b], wb[b]) for b in nb])
        iw = rng.integers(0, len(warm), len(warm))
        ic = rng.integers(0, len(cold), len(cold))
        cp = float(np.sum(wp * (0 - Vb_pres[ip])))
        for p in names:
            dp = float(np.sum(wp * (pres["r_" + p].values[ip] - Vb_pres[ip])))
            dw = wa_w * avalue(warm, PLANS[p])[iw].sum()
            dc = wa_c * avalue(cold, PLANS[p])[ic].sum()
            draw["pair"][p][t] = dp + dw + dc
            draw["warm"][p][t] = dp + 2 * dw
            draw["cold"][p][t] = dp + 2 * dc
            draw_cap[p][t] = dp + fcap[p] * (dw + dc)

    rows = []
    for p in names:
        r = {"plan": p}
        for L in libs:
            a = draw[L][p]
            d = a - draw[L]["shipped5"]
            r["d_" + L] = float(np.mean(a))
            r["ci_" + L] = "[%+.4f, %+.4f]" % (np.quantile(a, .025), np.quantile(a, .975))
            r["vs_" + L] = "%+.4f [%+.4f, %+.4f]" % (np.mean(d), np.quantile(d, .025),
                                                      np.quantile(d, .975))
        rows.append(r)
    for i, p in enumerate(names):
        a = draw_cap[p]
        rows[i].update(f=round(fcap[p], 3), capped=float(np.mean(a)),
                       ci_capped="[%+.4f, %+.4f]" % (np.quantile(a, .025),
                                                     np.quantile(a, .975)))
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))

    # ---- probe cap: absent inflow must fit the measured buckets
    print("\ncap and capped delta (cost from the present panel, gain scaled by f)")
    caps = []
    for p in names:
        pos = PLANS[p]
        cost = float(np.sum(pres.w.values * (pres["r_" + p].values - Vb)))
        rec = {"plan": p, "cost": cost}
        for L in ("warm", "cold"):
            ab = warm if L == "warm" else cold
            f25, f625 = inflow(ab, pos)
            f = min([1.0] + [(SHARES["r2_5"] / S_TOT) / f25 if f25 > 0 else 1.0,
                             (SHARES["r6_25"] / S_TOT) / f625 if f625 > 0 else 1.0])
            g = W_ABS * float(np.mean(avalue(ab, pos)))
            rec[L + "_f"] = f
            rec[L + "_uncapped"] = cost + g
            rec[L + "_capped"] = cost + f * g
        # pair: inflow is the average of the two panels, gain is their average
        f25 = 0.5 * (inflow(warm, pos)[0] + inflow(cold, pos)[0])
        f625 = 0.5 * (inflow(warm, pos)[1] + inflow(cold, pos)[1])
        f = min([1.0] + [(SHARES["r2_5"] / S_TOT) / f25 if f25 > 0 else 1.0,
                         (SHARES["r6_25"] / S_TOT) / f625 if f625 > 0 else 1.0])
        g = W_ABS * 0.5 * (float(np.mean(avalue(warm, pos)))
                           + float(np.mean(avalue(cold, pos))))
        rec["pair_f"] = f
        rec["pair_in2_5"] = f25
        rec["pair_in6_25"] = f625
        rec["pair_uncapped"] = cost + g
        rec["pair_capped"] = cost + f * g
        caps.append(rec)
    cap = pd.DataFrame(caps)
    print(cap[["plan", "cost", "pair_in2_5", "pair_in6_25", "pair_f",
               "pair_uncapped", "pair_capped", "warm_capped", "cold_capped"]]
          .to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

    out = dict(table=tab.to_dict("records"), cap=cap.to_dict("records"))
    (W / "an_mix_pairci.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print("\nsaved", W / "an_mix_pairci.json")


if __name__ == "__main__":
    main()

"""Idea 3 (third kind, frozen before running): POLARITY-VIEW ROUTING for dual-mode queries.

Project facts it is tied to:
  * bucket C is 109/137 dual-mode molecules (step-2 crostab);
  * an_neg measured that the spectrum model scores zero on [M-H]- candidates, so the
    negative view is uninformative and the pipeline's ordering falls back to prior;
  * eng1_rows carries per-candidate ranks under the positive and the negative view
    (f_model_views__pol_pos_rank / pol_neg_rank, 99 = not scored).

Primary rule (frozen): swap shipped ranks 1 and 2 iff the rank-2 row wins BOTH available
polarity views (rank strictly better under pos and under neg, both < 99).
Secondary rules reported for completeness, not crowned:
  S1: rank2 wins the positive view only.
  S2: rank2 wins the polarity view with the larger top1-top2 gap.
Same gain arithmetic and bootstrap as ag_c_rules.py. Writes work/ag_pol.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"
rng = np.random.default_rng(0)
COLS = ["f_model_views__pol_pos_rank", "f_model_views__pol_neg_rank",
        "f_model_views__pol_pos_gap", "f_model_views__pol_neg_gap"]


def boot(v, n=10000):
    v = np.asarray(v, float)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    b = v[idx].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


rk = pd.concat([pd.read_parquet(R / f"work/out_v69-fair{k}/rank_rows.parquet").assign(shard=k)
                for k in (0, 1, 2)], ignore_index=True)
rk["mid"] = rk.mid.astype(str)
e = pd.concat([pd.read_parquet(R / f"work/out_v69-fair{k}/eng1_rows.parquet",
                               columns=["mid", "key"] + COLS).assign(shard=k)
               for k in (0, 1, 2)], ignore_index=True)
e["mid"] = e.mid.astype(str)
e = e.drop_duplicates(["mid", "key"]).set_index(["mid", "key"])[COLS]

meta = {}
for k in (0, 1, 2):
    t = pd.read_parquet(R / f"work/msgpt/sim{k}_test.parquet",
                        columns=["molecule_id", "ionization_mode", "precursor_mz"])
    t["molecule_id"] = t.molecule_id.astype(str)
    m = t.ionization_mode.astype(str).str.lower()
    for mid, g in t.groupby("molecule_id"):
        gi = m.loc[g.index]
        meta[mid] = dict(pol=("pos" if gi.str.startswith("pos").all() else
                              "neg" if gi.str.startswith("neg").all() else "both"),
                         pmz=float(g.precursor_mz.iloc[0]))

rows = []
for mid, g in rk.groupby("mid"):
    sub = g[g.sub_rank <= 25].sort_values("sub_rank").reset_index(drop=True)
    ship = int(sub.is_truth.values.argmax() + 1) if (sub.is_truth == 1).any() else 0
    if len(sub) < 2:
        continue
    r1, r2 = sub.iloc[0], sub.iloc[1]
    row = dict(mid=mid, ship=ship, **meta.get(mid, {}))
    for tag, r in (("r1", r1), ("r2", r2)):
        try:
            v = e.loc[(mid, str(r.key))].values.astype(float)
        except KeyError:
            v = np.full(len(COLS), np.nan)
        row.update({f"{tag}_posrank": v[0], f"{tag}_negrank": v[1],
                    f"{tag}_posgap": v[2], f"{tag}_neggap": v[3]})
    rows.append(row)
df = pd.DataFrame(rows)


def available(r):
    p = np.isfinite(r.r1_posrank) and np.isfinite(r.r2_posrank) and r.r1_posrank < 99 and r.r2_posrank < 99
    n = np.isfinite(r.r1_negrank) and np.isfinite(r.r2_negrank) and r.r1_negrank < 99 and r.r2_negrank < 99
    return p, n


def prim(r):
    p, n = available(r)
    return p and n and r.r2_posrank < r.r1_posrank and r.r2_negrank < r.r1_negrank


def s1(r):
    p, n = available(r)
    return p and r.r2_posrank < r.r1_posrank


def s2(r):
    p, n = available(r)
    if p and n:
        if r.r1_posgap >= r.r1_neggap:
            return r.r2_posrank < r.r1_posrank
        return r.r2_negrank < r.r1_negrank
    return (p and r.r2_posrank < r.r1_posrank) or (n and r.r2_negrank < r.r1_negrank)


df["primary"] = df.apply(prim, axis=1)
df["s1"] = df.apply(s1, axis=1)
df["s2"] = df.apply(s2, axis=1)
n = len(df)
out = {"n": n, "primary_name": "rank2 wins both available polarity views"}


def ev(name, mask):
    m = mask.values & (df.ship.values > 0)
    gain = np.where(m & (df.ship.values == 2), 0.5, 0.0) + np.where(m & (df.ship.values == 1), -0.5, 0.0)
    Wn, Ln = int((m & (df.ship.values == 2)).sum()), int((m & (df.ship.values == 1)).sum())
    lo, hi = boot(gain)
    print(f"  {name:34s} fires={int(m.sum()):3d} W={Wn:3d} L={Ln:3d} "
          f"prec={(Wn/(Wn+Ln) if Wn+Ln else float('nan')):5.2f} dMRR={gain.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]")
    return dict(fires=int(m.sum()), W=Wn, L=Ln, d=float(gain.mean()), ci=[lo, hi])


print("n =", n, "| dual-mode:", int((df.pol == "both").sum()))
for nm, key in (("primary (both views)", "primary"), ("S1 (positive view)", "s1"), ("S2 (confident view)", "s2")):
    out[nm] = ev(nm, df[key])
    out[nm + " | both-mode"] = ev(nm + " | dual-mode only", df[key] & (df.pol == "both"))
    out[nm + " | pos-only"] = ev(nm + " | pos-only", df[key] & (df.pol == "pos"))

print("\nhow often are the polarity views available and disagreeing?")
p_av = df.apply(lambda r: available(r)[0], axis=1)
n_av = df.apply(lambda r: available(r)[1], axis=1)
print("  pos view available both rows:", int(p_av.sum()), "| neg view available:", int(n_av.sum()),
      "| both:", int((p_av & n_av).sum()))
print("  view ranks == 99 in shipped rank-1 rows: pos",
      int((df.r1_posrank >= 99).sum()), "neg", int((df.r1_negrank >= 99).sum()))

df.to_csv(W / "ag_pol_rows.csv", index=False)
(W / "ag_pol.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("\nsaved", W / "ag_pol.json")

"""AN_WEAKNEG: does the notebook's weak-group structure hold in negative mode?

Primary  work/r1bench/bench_npc.json (1016 MSG-train-free NP molecules)
Secondary work/out_v69-fair{0,1,2}/rank_rows.parquet (234 simulated-spectrum molecules)

Rank used
  primary   : project blend z(nn sc) + z(GLACIER ftA) + z(pop), GL missing -> molecule min,
              no GL at all -> constant 0 (what a GL-blind molecule sees; MRR 0.6625 on the
              655 GL-covered molecules = the 0.663 HANDOFF number).
  secondary : shipped-list position of the truth (sub_rank, 1..25; 99 = outside the top 25).

lib_max
  primary   : bench_npc has no library_max column -> analog = max neural query-candidate
              cosine (score index 0), the AN_SWAP convention.
  secondary : lib_max column in rank_rows.parquet (per molecule, constant).

mode
  primary   : spectra[].mode.
  secondary : eng1_rows f_n_pos/f_n_neg (the source ag_buckets2 settled on; sim test files
              cover only 119/234).

Statistic per cell: MRR mass by band (1, 2-5, 6-25), miss share, and band shares of MRR.
Bootstrap 10k, rng(0), molecule level.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
D = R / "work/r1bench"
OUT = R / "analysis/deepseek/work"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(0)
BUCKETS = [(0.0, 0.825, "<.825"), (0.825, 0.90, ".825-.90"), (0.90, 2.0, ">=.90")]


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def band_stats(ranks):
    """ranks: 1-based or 0/inf for outside the top 25. Returns masses and shares."""
    r = np.asarray(ranks, float)
    rr = np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)
    br2 = float(np.mean(rr * (r == 2)))
    b1 = float(np.mean(rr * (r == 1)))
    b2 = float(np.mean(rr * (r >= 2) * (r <= 5)))
    b3 = float(np.mean(rr * (r >= 6) * (r <= 25)))
    miss = float(np.mean(rr == 0))
    tot = b1 + b2 + b3
    sh = [b1 / tot if tot > 0 else np.nan, b2 / tot if tot > 0 else np.nan, b3 / tot if tot > 0 else np.nan]
    return dict(mrr1=b1, mrr2_5=b2, mrr6_25=b3, mrr=tot, miss=miss, r2_share=br2 / tot if tot > 0 else np.nan,
                r1_frac=float(np.mean(r == 1)),
                sh1=sh[0], sh2_5=sh[1], sh6_25=sh[2])


def boot_cell(ranks, n_boot=10000):
    r = np.asarray(ranks, float)
    n = len(r)
    out = {}
    idx = RNG.integers(0, n, size=(n_boot, n))
    keys = ("sh1", "sh2_5", "sh6_25", "r2_share", "miss", "r1_frac")
    vals = {k: [] for k in keys}
    for row in idx:
        s = band_stats(r[row])
        for k in keys:
            vals[k].append(s[k])
    for k in keys:
        a = np.asarray(vals[k], float)
        a = a[np.isfinite(a)]
        out[k] = (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if len(a) else (np.nan, np.nan)
    return out


# ---------------- primary ----------------
bench = json.load(open(D / "bench_npc.json"))
nn = json.load(open(D / "scores_neural_best_validation_model_npc.json"))
gl = json.load(open(D / "scores_glacier_ftA_bench_npc.json"))

prim = []
for m in bench:
    s = nn.get(m["mid"])
    cs = [c for c in m["cands"] if c["key"] in s] if s else []
    if len(cs) < 2 or not any(c["truth"] for c in cs):
        continue
    sc = z([s[c["key"]][2] for c in cs])
    pop = z([c["pop"] for c in cs])
    gm = gl.get(m["mid"]) or {}
    glv = np.array([gm.get(c["smiles"], np.nan) for c in cs], float)
    if np.isfinite(glv).any():
        glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)]))
    else:
        glf = np.zeros(len(cs))
    f = sc + z(glf) + pop
    ti = next(i for i, c in enumerate(cs) if c["truth"])
    rank = 1 + int(np.sum(f > f[ti]))
    modes = set(sp["mode"] for sp in m["spectra"])
    pol = "both" if modes == {"positive", "negative"} else ("pos" if modes == {"positive"} else "neg")
    prim.append(dict(mid=m["mid"], pol=pol, lib=max(s[c["key"]][0] for c in cs), rank=rank,
                     gl_cov=bool(np.isfinite(glv).any()), n=len(cs)))
P = pd.DataFrame(prim)
print("primary n", len(P), "| MRR", round(band_stats(P["rank"])["mrr"], 4),
      "| GL-covered MRR", round(band_stats(P.loc[P.gl_cov, "rank"])["mrr"], 4))
P["b"] = pd.cut(P.lib, [0.0, 0.825, 0.90, 2.0], labels=["<.825", ".825-.90", ">=.90"], include_lowest=True)

# ---------------- secondary ----------------
parts = []
for k in (0, 1, 2):
    rr = pd.read_parquet(R / f"work/out_v69-fair{k}/rank_rows.parquet")
    rr["mid"] = rr.mid.astype(str)
    e1 = pd.read_parquet(R / f"work/out_v69-fair{k}/eng1_rows.parquet", columns=["mid", "f_n_pos", "f_n_neg"])
    e1["mid"] = e1.mid.astype(str)
    mo = e1.groupby("mid")[["f_n_pos", "f_n_neg"]].first()
    for mid, g in rr.groupby("mid"):
        tr = g[g.is_truth == 1]
        if len(tr) != 1 or mid not in mo.index:
            continue
        npos, nneg = int(mo.loc[mid, "f_n_pos"]), int(mo.loc[mid, "f_n_neg"])
        pol = "pos" if nneg == 0 else ("neg" if npos == 0 else "both")
        sr = int(tr.iloc[0].sub_rank)
        parts.append(dict(mid=mid, shard=k, pol=pol, lib=float(g.lib_max.iloc[0]),
                          rank=sr if 1 <= sr <= 25 else 0, n=len(g)))
S = pd.DataFrame(parts)
S["b"] = pd.cut(S.lib, [0.0, 0.825, 0.90, 2.0], labels=["<.825", ".825-.90", ">=.90"], include_lowest=True)
print("secondary n", len(S), "| MRR", round(band_stats(S["rank"])["mrr"], 4))

# ---------------- tables ----------------
def table(df, label):
    print(f"\n===== {label} =====")
    print("cell           n    MRR   r1    2-5   6-25  miss  |  share1   share2-5  share6-25")
    res = {}
    for pol in ("pos", "both", "neg"):
        for _, _, b in BUCKETS:
            g = df[(df.pol == pol) & (df.b == b)]
            if len(g) == 0:
                continue
            s = band_stats(g["rank"])
            ci = boot_cell(g["rank"].tolist())
            print(f"{pol:4s} {b:9s} {len(g):4d}  {s['mrr']:.3f} {s['mrr1']:.3f} {s['mrr2_5']:.3f} "
                  f"{s['mrr6_25']:.3f} {s['miss']:.3f}  |  {s['sh1']:.3f} [{ci['sh1'][0]:.2f},{ci['sh1'][1]:.2f}]  "
                  f"{s['sh2_5']:.3f} [{ci['sh2_5'][0]:.2f},{ci['sh2_5'][1]:.2f}]  "
                  f"{s['sh6_25']:.3f} [{ci['sh6_25'][0]:.2f},{ci['sh6_25'][1]:.2f}]  "
                  f"r2only {s['r2_share']:.3f}  r1frac {s['r1_frac']:.3f}  "
                  f"missCI[{ci['miss'][0]:.2f},{ci['miss'][1]:.2f}]")
            res[f"{pol}|{b}"] = dict(n=len(g), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()},
                                     ci={k: [round(x, 4) for x in v] for k, v in ci.items()})
    return res


res = dict(primary=table(P, "PRIMARY bench_npc (rank = z(nn)+z(gl_ftA)+z(pop); lib = max neural cosine)"),
           secondary=table(S, "SECONDARY out_v69-fair (rank = shipped sub_rank; lib = lib_max)"))

# notebook-shaped comparison on primary: pos-only & cos<0.825 vs the rest
w = P[(P.pol == "pos") & (P.b == "<.825")]
o = P[~((P.pol == "pos") & (P.b == "<.825"))]
for nm, g in (("weak-analog pos&<.825", w), ("everything else", o)):
    s = band_stats(g["rank"]); print(f"\n{nm}: n={len(g)} MRR {s['mrr']:.3f} r1 {s['mrr1']:.3f} "
                                   f"2-5 {s['mrr2_5']:.3f} 6-25 {s['mrr6_25']:.3f} miss {s['miss']:.3f} "
                                   f"| share 2-5 {s['sh2_5']:.3f}")
res["weak_vs_rest"] = {nm: dict(n=len(g), **band_stats(g["rank"])) for nm, g in
                       (("weak_analog", w), ("else", o))}

# sensitivity: neural-only rank and gl-weight-0
for nm, wgl, wsp in (("nn_only", 0.0, 0.0), ("nn+pop_no_gl", 0.0, 1.0)):
    rk = []
    for m in bench:
        s = nn.get(m["mid"]); cs = [c for c in m["cands"] if c["key"] in s] if s else []
        if len(cs) < 2 or not any(c["truth"] for c in cs):
            continue
        f = z([s[c["key"]][2] for c in cs]) + wsp * z([c["pop"] for c in cs])
        ti = next(i for i, c in enumerate(cs) if c["truth"])
        rk.append(1 + int(np.sum(f > f[ti])))
    print(f"\nsensitivity {nm}: n={len(rk)} MRR {band_stats(rk)['mrr']:.3f} share2-5 {band_stats(rk)['sh2_5']:.3f}")
    P_s = P.assign(rank=rk)
    r2 = P_s[P_s.pol == "neg"]
    print("   neg share2-5", round(band_stats(r2['rank'])['sh2_5'], 3), "share1", round(band_stats(r2['rank'])['sh1'], 3),
          "miss", round(band_stats(r2['rank'])['miss'], 3))

(OUT / "an_weakneg.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
P.to_parquet(OUT / "an_weakneg_primary_rows.parquet", index=False)
S.to_parquet(OUT / "an_weakneg_secondary_rows.parquet", index=False)
print("\nsaved", OUT / "an_weakneg.json")

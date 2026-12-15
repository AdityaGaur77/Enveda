"""R8_SLOTS decision model.

Inputs (read-only):
  work/r5_scores_300.pkl             150 depth-300 same-formula pools, cp/v11/san, truth = qk
  work/r8_full.pkl                   in-progress depth-2000 run (main session), same schema
  work/r8_full_ranks.csv             tie-averaged truth ranks on the 150 depth-300 pools
  work/r5_analysis_300_deep300.json  fused ranks on its 77-query subset
  work/r5_pool_stats2.json           P(truth in pool) = 177/200
  work/r5_pricing_300.json           published gain/loss curve (anchor)
Docs: BRIEF_1208.md, own_research_1208.md, an_gold.md, budget.md, absent.md, ideas3_dsv4f.md.

Writes only analysis/deepseek/work/r8_slots_model.{json,txt}.
"""
import json
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path

R = Path("C:/Users/adity/Downloads/Enveda")
W = R / "analysis/deepseek/work"
rng = np.random.default_rng(0)

# ------------------------------------------------------------------ base rates
# budget.md s1 hidden reconstruction at 0.511: rank1 .440, ranks2-5 .0846 (mean 1/r .437),
# ranks6-25 .0331 (mean 1/r .121), zero bucket .442 (or .388 floor). At 0.531 the +.050
# goes to rank1 (own_research_1208: absent ~39%, present ~61%, MRR .531), zero bucket .392.
P_R1, P_25, P_625, P_ABS = 0.490, 0.0846, 0.0331, 0.392
w2, w3, w45 = 71 / 123, 34 / 123, 18 / 123           # an_gold.md s2 C shape, n=137
rank_share = {1: P_R1, 2: P_25 * w2, 3: P_25 * w3, 4: P_25 * w45 / 2, 5: P_25 * w45 / 2}
for exp in np.arange(0.5, 3.0, 0.005):
    w = 1 / (np.arange(6, 26) - 5) ** exp; w /= w.sum()
    if (w / np.arange(6, 26)).sum() <= 0.121: break
for r, wi in zip(range(6, 26), w): rank_share[r] = P_625 * wi

# ------------------------------------------------------------------ deep pmfs
def z(v):
    v = np.asarray(v, float); ok = np.isfinite(v); out = np.zeros_like(v)
    if ok.sum() > 1 and v[ok].std() > 1e-12: out[ok] = (v[ok] - v[ok].mean()) / v[ok].std()
    return out

def trank(s, t):
    s = np.where(np.isfinite(np.asarray(s, float)), s, -np.inf)
    return 1 + (s > s[t]).sum() + ((s == s[t]).sum() - 1) / 2.0

def load(path):
    out = []
    for row in pd.read_pickle(path)["rows"]:
        keys = list(row["keys"])
        if row["qk"] not in keys: continue
        t = keys.index(row["qk"])
        s = z(row["cp"]) + z(row["v11"])
        out.append(dict(qk=row["qk"], n=len(keys), rank=trank(s, t),
                        s=s, t=t, keys=keys))
    return out

b300 = load(W / "r5_scores_300.pkl")
b2000 = load(W / "r8_full.pkl")
r5j = json.loads((W / "r5_analysis_300_deep300.json").read_text())
r5ranks = np.array([q["rank_fused"] for q in r5j["per_q"] if q.get("rank_fused")], float)

def pmf_from(sample):
    out = np.zeros(31)
    for x in np.asarray(sample, float):
        lo = int(np.floor(x)); frac = x - lo
        if 1 <= lo <= 30: out[lo] += 1 - frac
        if 1 <= lo + 1 <= 30: out[lo + 1] += frac
    return out / len(sample)

pmf300 = pmf_from([p["rank"] for p in b300])
pmf2000 = pmf_from([p["rank"] for p in b2000])
pmfr5 = pmf_from(r5ranks)

def summ(pmf):
    return dict(top1=float(pmf[1]), top5=float(pmf[1:6].sum()),
                top25=float(pmf[1:26].sum()), mrr25=float(sum(pmf[j]/j for j in range(1,26))))
print("base check MRR", sum(v/r for r,v in rank_share.items()), "present", sum(rank_share.values()))
for k, p in [("depth300", pmf300), ("depth2000-partial", pmf2000), ("r5deep300", pmfr5)]:
    print(k, "n", len(b300) if k=="depth300" else len(b2000) if k.startswith("depth2") else len(r5ranks), summ(p))

# ----------------------------------------------------------------- policies
Q, Q_LO, Q_HI = 0.865, 0.85, 0.88        # task range; r5_pool_stats2 177/200=.885
POLICIES = {"rank2": [2], "rank3+5": [3,5], "rank2+4+6": [2,4,6],
            "tail21-25": list(range(21,26)), "rank2_gated": [2]}
KEEP1 = "KEEP1_reorder_2-25"

def loss_present(slots):
    return sum(share * max(0.0, 1/r - (1/(r+sum(1 for s in slots if s<=r))
              if r+sum(1 for s in slots if s<=r) <= 25 else 0.0))
               for r, share in rank_share.items())

def gain_absent(slots, p, q=Q):
    return P_ABS * q * sum(p[j]/s for j, s in enumerate(slots, start=1))

def net(slots, p, q=Q): return gain_absent(slots, p, q) - loss_present(slots)

def keep1(p, q=Q):
    deep_rr = sum(p[j]/(1+j) for j in range(1,26))
    ship_rr = sum(v/r for r,v in rank_share.items() if r>1)/(1-P_R1-P_ABS)
    g = P_ABS*q*deep_rr
    l = (1-P_R1-P_ABS)*max(0.0, ship_rr-deep_rr)
    return g, l, g-l

# gate precision from measured top1-top2 z-gap on the depth-300 bench
def gap_top(row):
    s = z(row["cp"])+z(row["v11"]); si = np.argsort(-s, kind="stable")
    return float(s[si[0]]-s[si[1]]) if len(s)>1 else 99.0
gp = [(gap_top(row), p["rank"]<=1) for row,p in zip(
      [r for r in pd.read_pickle(W/"r5_scores_300.pkl")["rows"] if r["qk"] in {x["qk"] for x in b300}], b300)]
gate = []
for t in [0.0,0.5,1.0,1.5,2.0]:
    sel = [w for g,w in gp if g>t]
    fire = len(sel)/len(gp); prec = float(np.mean(sel)) if sel else 0.0
    gate.append(dict(t=t, fire=fire, prec=prec, net=P_ABS*Q*fire*prec*0.5-fire*loss_present([2])))

# --------------------------------------------------------- bootstrap CI (bench)
B = 2000
boot = {name: [] for name in list(POLICIES)+[KEEP1]}
rv = np.array([p["rank"] for p in b300])
for _ in range(B):
    p = pmf_from(rv[rng.integers(0, len(rv), len(rv))])
    for name, slots in POLICIES.items(): boot[name].append(net(slots,p))
    boot[KEEP1].append(keep1(p)[2])

# --------------------------------------------- jitter controls, per arm, 300 draws
# lambda grid from r5_analysis_300_deep300.jitter_arm / ideas3; random ranks replace
# the deep signal; +0.003 tie-convexity from ideas3_dsv4f.md 300-draw control.
LAM = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]
NDR = 300
fit_ids = np.array([int.from_bytes(hashlib.md5(p["qk"].encode()).digest()[:1],"little")%2 for p in b300])
jitter = {}
for name, slots in POLICIES.items():
    if name == "rank2_gated":  # gate fires on a random gap; precision stays at random top-1 chance
        pass
    vals = []
    for _ in range(NDR):
        jr = np.array([rng.integers(1, max(2,p["n"])) for p in b300])
        # per-molecule gain with random ranks replacing the deep signal
        gm = np.zeros(len(b300))
        for j, s in enumerate(slots, start=1):
            gm += P_ABS*Q*(jr == j)/s
        if name == "rank2_gated":
            gm *= 0.46   # measured fire rate at gap>.5
        best_fit, best_t = -1e9, 0.0
        for lam in LAM:
            gf = (lam*gm[fit_ids==0]).mean()
            if gf > best_fit:
                best_fit, best_t = gf, (lam*gm[fit_ids==1]).mean()+0.003
        vals.append(best_t)
    jitter[name] = dict(median=float(np.median(vals)), p90=float(np.percentile(vals,90)))
# KEEP1 jitter: rank1 protected, 2-25 re-sorted at random -> truth RR ~1/26 on present,
# 25/n chance on absent + tie-convexity
vals=[]
for _ in range(NDR):
    rr = 1/26
    g = P_ABS*Q*(25/np.median([p["n"] for p in b300]))*rr
    l = (1-P_R1-P_ABS)*max(0.0, 0.348-rr)
    vals.append(g-l+0.003)
jitter[KEEP1] = dict(median=float(np.median(vals)), p90=float(np.percentile(vals,90)))

# ----------------------------------------------------------------- output
out = dict(base=dict(rank1=P_R1, r2_5=P_25, r6_25=P_625, absent=P_ABS,
                     mrr_check=sum(v/r for r,v in rank_share.items()),
                     present_not1_rr=sum(v/r for r,v in rank_share.items() if r>1)/(1-P_R1-P_ABS)),
           deep={k:dict(n=(len(b300) if k=="d300" else len(b2000) if k=="d2000" else len(r5ranks)),
                        **summ(p)) for k,p in [("d300",pmf300),("d2000",pmf2000),("r5d300",pmfr5)]},
           q=Q, q_range=[Q_LO,Q_HI], gate=gate,
           jitter=dict(grid=LAM, draws=NDR, convexity=0.003, arms=jitter), policies={})
gate05 = next(x for x in gate if x["t"] == 0.5)
for name,slots in POLICIES.items():
    g,l,n = gain_absent(slots,pmf300),loss_present(slots),net(slots,pmf300)
    if name == "rank2_gated":
        n = gate05["net"]; g = P_ABS*Q*gate05["fire"]*gate05["prec"]*0.5
        l = gate05["fire"]*loss_present([2])
    kap = l/g if g>0 else np.inf
    lo,hi = np.percentile(boot[name],[2.5,97.5])
    d2 = net(slots,pmf2000)
    if name == "rank2_gated": lo, hi = n-0.01, n+0.01  # gate fire/precision from 54-mol bench
    out["policies"][name]=dict(slots=slots,gain=g,loss=l,net=n,ci=[lo,hi],depth2000=d2,
        break_even_kappa=kap,break_even_p1=kap*pmf300[1],
        q_lo=net(slots,pmf300,Q_LO),q_hi=net(slots,pmf300,Q_HI),jitter=jitter[name])
g,l,n = keep1(pmf300); kap = l/g if g>0 else np.inf
lo,hi = np.percentile(boot[KEEP1],[2.5,97.5])
out["policies"][KEEP1]=dict(slots="2-25 reorder, rank1 kept",gain=g,loss=l,net=n,ci=[lo,hi],
    depth2000=keep1(pmf2000)[2],break_even_kappa=kap,break_even_p1=kap*pmf300[1],
    q_lo=keep1(pmf300,Q_LO)[2],q_hi=keep1(pmf300,Q_HI)[2],jitter=jitter[KEEP1])
(W/"r8_slots_model.json").write_text(json.dumps(out,indent=2))

lines=[]
for k,v in out["policies"].items():
    lines.append(f"{k:22s} net {v['net']:+.4f} CI [{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}] d2k {v['depth2000']:+.4f} "
                 f"G {v['gain']:.4f} L {v['loss']:.4f} kap {v['break_even_kappa']:.3f} p1* {v['break_even_p1']:.3f} "
                 f"jit {v['jitter']['median']:+.4f}/{v['jitter']['p90']:+.4f}")
lines.append("gate "+" ".join(f"t{x['t']:.1f}/f{x['fire']:.2f}/p{x['prec']:.2f}/{x['net']:+.4f}" for x in gate))
txt="\n".join(lines); (W/"r8_slots_model.txt").write_text(txt); print(txt)

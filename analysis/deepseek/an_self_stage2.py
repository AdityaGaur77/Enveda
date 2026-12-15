"""AN-SELF stage 2: train-only anchors vs train + test-to-test pseudo anchors on the bench.

Inputs (all produced by the frozen bench path):
  work/an_self/stage1_meta.parquet        per-query base top-25 + confidence stats (an_self_stage1.py)
  work/an_self/cache/<key>.npz            packed Morgan bits + v66 SIM scores of the +/-10 ppm window
  work/an_self/pairs.parquet              test-test modified-cosine graph (an_self_pairs.py)
  work/analog_var_neighbors_2ad.parquet   train anchors, deployed rules, keep-8 (an_var.md)

A pseudo entry is (other query's spectrum, that query's base rank-1 SMILES).  For target t the pseudo
anchors are the entries of the gate-passing queries q with modified cosine >= tau_nb between the two
query spectra (notebook build_graph rule: same adduct, >=6 matched peaks); weight = cos**4, like a
train anchor.  Aggregations:
  amax : max_j cos_j**4 * Tanimoto(candidate, structure_j)   (what the shipped cell does)
  sum  : sum_j cos_j**4 * Tanimoto(candidate, structure_j)   (the task's literal vote)
The top 5 new structures are inserted at output ranks 2,4,6,8,10 into the base top-25 (shipped merge).
Truth = pop.key.  Leak rule: drop any anchor whose structure has the target truth's competition metric
identity (canon InChIKey-14 + heavy-atom composition), train and pseudo alike.

Run: py -3.14 -X utf8 analysis/deepseek/an_self_stage2.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis" / "deepseek"))
import analog_bench as ab
import analog_variants as av
import an_cold_leak as leak
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
WORK = ab.WORK
SELF = WORK / "an_self"
POS = (2, 4, 6, 8, 10)
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
K_TRAIN = 5


def canon(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def fp_of(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return GEN.GetFingerprintAsNumPy(m)


def m25(r):
    return 1.0 / r if (r is not None and r == r and r <= 25) else 0.0


def m5(r):
    return 1.0 / (2.0 * r) if (r is not None and r == r and r <= 5) else 0.0


def boot_paired(df, arm, base, col, n_boot=4000, seed=11):
    rng = np.random.default_rng(seed)
    a = df[arm + "|" + col].astype(float).values
    b = df[base + "|" + col].astype(float).values
    n = len(a)
    idx = rng.integers(0, n, (n_boot, n))
    d = (a[idx] - b[idx]).mean(1)
    return dict(mean=float(a.mean() - b.mean()), lo95=float(np.quantile(d, .025)),
                hi95=float(np.quantile(d, .975)), p_le0=float((d <= 0).mean()))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", default="analog_var_neighbors_2ad.parquet")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    meta = pd.read_parquet(SELF / "stage1_meta.parquet").set_index("key")
    good = pd.read_parquet(SELF / "base_top1.parquet").set_index("key")
    pop = pd.read_parquet(WORK / "big_depth_population.parquet").set_index("key")
    pairs = pd.read_parquet(SELF / "pairs.parquet")
    pcos = {}
    for r in pairs.itertuples(index=False):
        pcos[(str(r.a), str(r.b))] = float(r.cos)
        pcos[(str(r.b), str(r.a))] = float(r.cos)

    nb = pd.read_parquet(WORK / args.nb)
    train_sm = {}
    for r in nb.itertuples(index=False):
        train_sm.setdefault(str(r.key), []).append((str(r.smiles), float(r.modcos)))

    kt = pd.read_parquet(ROOT / "work/siteloc/keys.parquet")
    truth_sm = dict(zip(kt.key.astype(str), kt.smiles.astype(str)))
    keys = list(meta.index)
    truth_mid = {k: leak.metric_identity(truth_sm.get(k)) for k in keys}
    print("truth metric ids", sum(v is not None for v in truth_mid.values()), "/", len(keys),
          " truth smiles", sum(bool(truth_sm.get(k)) for k in keys))

    # ---------------- gate fitting on the bench (label precision only, no arm delta) ----------------
    g = good.loc[keys]
    gates, gthr = {}, {}
    gates["none"] = set(k for k in keys if isinstance(meta.loc[k, "top1_smiles"], str))
    for frac in (0.10, 0.20, 0.30):
        thr = float(g.gap_z.quantile(1 - frac))
        gates[f"top{int(round(frac*100))}"] = set(g.index[g.gap_z >= thr])
        gthr[f"top{int(round(frac*100))}"] = thr
    best = None
    for thr in sorted(g.gap_z.unique()):
        kept = g[g.gap_z >= thr]
        if len(kept) < 10:
            continue
        prec = float(kept.exact.mean())
        if best is None or prec > best[1] + 1e-12 or (abs(prec - best[1]) < 1e-12 and len(kept) > best[2]):
            best = (float(thr), prec, len(kept))
    gates["fit"] = set(g.index[g.gap_z >= best[0]]) if best else set()
    gthr["fit"] = best[0] if best else None
    gates["oracle"] = set(keys)
    print("gates", {k: len(v) for k, v in gates.items()}, "fit thr/prec/n", best)

    # ---------------- union structure set ----------------
    structs, sidx = [], {}

    def sid(s):
        c = canon(s)
        if not c:
            return None
        if c in sidx:
            return sidx[c]
        sidx[c] = len(structs)
        structs.append(dict(canon=c, fp=fp_of(s), mid=leak.metric_identity(s)))
        return sidx[c]

    for k in keys:
        for s, w in train_sm.get(k, []):
            sid(s)
    for k in keys:
        sid(meta.loc[k, "top1_smiles"])
        sid(truth_sm.get(k))
    A = np.asarray([x["fp"] for x in structs], np.float32)
    MID = [x["mid"] for x in structs]
    print("union structures", len(structs))

    train_anchors = {k: [(sid(s), w) for s, w in train_sm.get(k, []) if sid(s) is not None] for k in keys}
    lab_default = {k: sid(meta.loc[k, "top1_smiles"]) for k in keys}
    lab_oracle = {k: sid(truth_sm.get(k)) for k in keys}

    leak_hits = sum(1 for k in keys for j, _ in train_anchors[k]
                    if MID[j] is not None and MID[j] == truth_mid[k])
    print("train anchors matching truth metric identity:", leak_hits)

    # ---------------- per-target cache of the window ----------------
    ab._init()
    mass = pop["mass"].astype(float).to_dict()

    def window_keys(t):
        tol = float(mass[t]) * ab.PPM * 1e-6
        lo = int(np.searchsorted(ab._W["mass"], float(mass[t]) - tol, "left"))
        hi = int(np.searchsorted(ab._W["mass"], float(mass[t]) + tol, "right"))
        return [ab._W["ik"][i].decode("ascii", "ignore") for i in range(lo, hi)]

    # ---------------- configs ----------------
    rng = np.random.default_rng(5)
    fit_keys = sorted(gates["fit"])
    perm_maps = []
    for s in range(3):
        order = rng.permutation(len(fit_keys))
        perm_maps.append({q: fit_keys[i] for q, i in zip(fit_keys, order)})
    configs = [dict(name="train", gate=None, tau=0.0, lab=None, train=True, aggs=("amax", "sum"))]
    for gate in ("none", "top10", "top20", "top30", "fit"):
        configs.append(dict(name="p" + gate, gate=gate, tau=0.6, lab="default", train=True,
                            aggs=("amax", "sum")))
    configs.append(dict(name="po", gate="top10", tau=0.6, lab="default", train=False,
                        aggs=("amax", "sum")))
    configs.append(dict(name="oracle", gate="oracle", tau=0.6, lab="oracle", train=True,
                        aggs=("amax", "sum")))
    configs.append(dict(name="oro", gate="oracle", tau=0.6, lab="oracle", train=False,
                        aggs=("amax", "sum")))
    for tau in (0.5, 0.7):
        configs.append(dict(name="pfit_t%d" % int(tau * 10), gate="fit", tau=tau, lab="default",
                            train=True, aggs=("amax", "sum")))
    for i, pm in enumerate(perm_maps):
        configs.append(dict(name="perm%d_fit" % i, gate="fit", tau=0.6, lab="default", train=True,
                            aggs=("amax", "sum"), permute=pm))
    print("configs", len(configs))

    def anchors_for(t, cfg):
        tr = sorted(train_anchors[t], key=lambda x: -x[1])[:K_TRAIN] if cfg["train"] else []
        ps = []
        if cfg["gate"]:
            lab = lab_oracle if cfg["lab"] == "oracle" else lab_default
            pm = cfg.get("permute")
            for q in gates[cfg["gate"]]:
                if q == t:
                    continue
                c = pcos.get((t, q))
                if c is None or c < cfg["tau"]:
                    continue
                src = pm.get(q, q) if pm else q
                j = lab.get(src)
                if j is None:
                    continue
                if MID[j] is not None and MID[j] == truth_mid[t]:
                    continue
                ps.append((j, c))
            ps.sort(key=lambda x: -x[1])
            ps = ps[:5]
        return tr, ps

    ranks = {f"{cfg['name']}_{agg}": {} for cfg in configs for agg in cfg["aggs"]}
    bench_rank = {f"{cfg['name']}_{agg}": {} for cfg in configs for agg in cfg["aggs"]}
    detail = []
    usage = {}
    for cfg in configs:
        usage[cfg["name"]] = dict(targets_with_pseudo=0, pairs=0, wrong=0, tans=[], cos=[])

    for t in keys:
        z = np.load(SELF / "cache" / f"{t}.npz")
        n = int(z["n_rows"])
        E = np.unpackbits(z["E"], axis=1)[:, :A.shape[1]].astype(np.float32)
        ok = z["ok"].astype(bool)
        keysw = window_keys(t)
        if len(keysw) != n:
            raise RuntimeError("window mismatch %s %d %d" % (t, len(keysw), n))
        base_order = str(meta.loc[t, "base_order"]).split(";")
        bset = set(base_order)
        ix = np.where(ok)[0]
        Es = E[ix]
        sumE = Es.sum(1)
        ft = fp_of(truth_sm.get(t)) if truth_sm.get(t) else None
        for cfg in configs:
            tr, ps = anchors_for(t, cfg)
            cols = [j for j, _ in tr] + [j for j, _ in ps]
            if not cols:
                for agg in cfg["aggs"]:
                    ranks[f"{cfg['name']}_{agg}"][t] = None
                    bench_rank[f"{cfg['name']}_{agg}"][t] = None
                continue
            cols_u, inv = np.unique(np.asarray(cols), return_inverse=True)
            allw = tr + ps
            w_u = np.zeros(len(cols_u))
            for i, c in enumerate(inv):
                w_u[c] += allw[i][1] ** 4
            inter = Es @ A[cols_u].T
            T = np.clip(inter / (sumE[:, None] + A[cols_u].sum(1)[None, :] - inter + 1e-9), 0, 1)
            # per-anchor-source score, to attribute each inserted structure to train or pseudo support
            tr_mask = np.zeros(len(cols_u), bool)
            for i, c in enumerate(inv[:len(tr)]):
                tr_mask[c] = True
            for agg in cfg["aggs"]:
                P = T * w_u[None, :]
                if agg == "amax":
                    v = np.full(n, -np.inf)
                    v[ix] = P.max(1) if len(cols_u) else 0.0
                    vt = (P[:, tr_mask].max(1) if tr_mask.any() else np.full(n, -1.0))
                    vp = (P[:, ~tr_mask].max(1) if (~tr_mask).any() else np.full(n, -1.0))
                else:
                    v = np.full(n, -np.inf)
                    v[ix] = P.sum(1) if len(cols_u) else 0.0
                    vt = (P[:, tr_mask].sum(1) if tr_mask.any() else np.zeros(n))
                    vp = (P[:, ~tr_mask].sum(1) if (~tr_mask).any() else np.zeros(n))
                cand = av.dedup_order(keysw, v)
                rb = (cand.index(t) + 1) if t in cand else None
                new = [c for c in cand if c not in bset][:5]
                ranks[f"{cfg['name']}_{agg}"][t] = av.merged_rank(base_order, new, POS, t)
                bench_rank[f"{cfg['name']}_{agg}"][t] = rb
                if cfg["name"] in ("pfit", "pnone", "oracle", "oro", "ptop10", "po"):
                    row = {kk: ii for ii, kk in enumerate(keysw)}
                    for c in new:
                        r = row.get(c)
                        if r is None:
                            continue
                        detail.append(dict(cfg=cfg["name"], agg=agg, target=t, cand=c,
                                           merged=ranks[f"{cfg['name']}_{agg}"][t],
                                           pseudo_win=bool(vp[r] > vt[r])))
            if cfg["name"] in ("pfit", "pnone", "oracle", "oro", "ptop10", "po"):
                u = usage[cfg["name"]]
                u["targets_with_pseudo"] += int(bool(ps))
                for j, w in ps:
                    u["pairs"] += 1
                    u["wrong"] += int(bool(truth_mid[t] is not None and MID[j] != truth_mid[t]))
                    u["cos"].append(round(w, 3))
                    if ft is not None:
                        f2 = structs[j]["fp"]
                        i2 = float(ft @ f2)
                        u["tans"].append(i2 / (ft.sum() + f2.sum() - i2 + 1e-9))

    df = pd.DataFrame(ranks, index=keys)
    df.index.name = "key"
    df.to_parquet(SELF / f"arm_ranks{args.tag}.parquet")
    br = pd.DataFrame(bench_rank, index=keys)
    br.to_parquet(SELF / f"arm_bench_rank{args.tag}.parquet")

    for c in df.columns:
        df[c + "|m25"] = df[c].apply(m25)
        df[c + "|m5"] = df[c].apply(m5)
    base_col = "train_amax"
    out_boot = {}
    for name in df.columns:
        if name in (base_col,) or name.endswith(("|m25", "|m5")):
            continue
        out_boot[name] = dict(mrr25=boot_paired(df, name, base_col, "m25"),
                              mrr5=boot_paired(df, name, base_col, "m5"))

    diag = {}
    for name in [c for c in df.columns if not c.endswith(("|m25", "|m5"))]:
        r = df[name].astype(float)
        b = br[name].astype(float)
        diag[name] = dict(mrr25=float(r.apply(m25).mean()), mrr5=float(r.apply(m5).mean()),
                          top1=float((r == 1).mean()), top5=float((r <= 5).mean()),
                          found=int(r.notna().sum()),
                          bench_mrr5=float(b.apply(m5).mean()),
                          bench_top5=float((b <= 5).mean()))

    base_r = meta.loc[keys, "rank_model"].astype(float)
    b25 = base_r.apply(lambda r: 1.0 / r if r and r <= 25 else 0.0)
    b5 = base_r.apply(lambda r: 1.0 / (2 * r) if r and r <= 5 else 0.0)
    print("\nbase rank_model mrr25 %.5f mrr5 %.5f" % (b25.mean(), b5.mean()))
    print("%-16s %8s %8s %8s %6s %6s  %s" % ("arm", "mrr25", "mrr5", "bench", "top1", "top5",
                                              "d-mrr25 vs shipped [95%] / d-mrr5 [95%]"))
    for name, d in sorted(diag.items(), key=lambda kv: -kv[1]["mrr25"]):
        b = out_boot.get(name)
        s = ""
        if b:
            s = "%+.4f [%+.4f,%+.4f] / %+.4f [%+.4f,%+.4f]" % (
                b["mrr25"]["mean"], b["mrr25"]["lo95"], b["mrr25"]["hi95"],
                b["mrr5"]["mean"], b["mrr5"]["lo95"], b["mrr5"]["hi95"])
        print("%-16s %8.5f %8.5f %8.5f %6.2f %6.2f  %s" % (name, d["mrr25"], d["mrr5"],
                                                           d["bench_mrr5"], d["top1"], d["top5"], s))
    print("\nusage", json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                   for kk, vv in v.items()} for k, v in usage.items()}, indent=1))
    print("gates", {k: len(v) for k, v in gates.items()}, "thr", gthr)

    # paired deltas within an aggregation (train-only vs train+pseudo) and across aggregations
    pairs_to_test = [("train_sum", "train_amax"), ("pnone_sum", "train_sum"),
                     ("pfit_sum", "train_sum"), ("oracle_sum", "train_sum"),
                     ("pnone_amax", "train_amax"), ("pfit_amax", "train_amax"),
                     ("oracle_amax", "train_amax"), ("oro_sum", "train_sum"),
                     ("oro_amax", "train_amax")]
    out_pairs = {}
    for a, b in pairs_to_test:
        out_pairs[f"{a} vs {b}"] = dict(mrr25=boot_paired(df, a, b, "m25"),
                                        mrr5=boot_paired(df, a, b, "m5"))
    print("\npaired deltas within aggregation")
    for k, v in out_pairs.items():
        print("  %-34s d25 %+.5f [%+.5f,%+.5f] p<=0 %.3f   d5 %+.5f [%+.5f,%+.5f]"
              % (k, v["mrr25"]["mean"], v["mrr25"]["lo95"], v["mrr25"]["hi95"], v["mrr25"]["p_le0"],
                 v["mrr5"]["mean"], v["mrr5"]["lo95"], v["mrr5"]["hi95"]))

    det = pd.DataFrame(detail)
    det.to_parquet(SELF / f"detail{args.tag}.parquet", index=False)
    print("\npseudo-supported inserted structures by config")
    if len(det):
        print(det.groupby(["cfg", "agg"]).agg(n=("cand", "size"), pseudo_win=("pseudo_win", "sum"))
              .to_string())

    out = dict(diag=diag, boot_vs_shipped=out_boot, pairs=out_pairs,
               usage={k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                          for kk, vv in v.items()} for k, v in usage.items()},
               gates={k: sorted(v) for k, v in gates.items()}, gthr=gthr,
               base=dict(mrr25=float(b25.mean()), mrr5=float(b5.mean())),
               rows=df.reset_index().to_dict("records"))
    (SELF / f"stage2{args.tag}.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("saved", SELF / f"stage2{args.tag}.json")


if __name__ == "__main__":
    main()

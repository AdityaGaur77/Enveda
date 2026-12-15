"""AN_GATE step 2: gate comparison on the v69-fair clean sim.

Question: the public 0.524 notebook reranks only outside its 'weak' gate (lib_max < 0.825, extlib left
rank 1 alone, positive mode). On the leak-free judge, does a gate built from a signal the public authors
do NOT use separate helped vs hurt queries better?

Protocol (frozen before the fit half was looked at):
- Judge: work/out_v69-fair0..2 (234 np molecules; engine-1 = FPNet A + newranker_npfree, engine-2 =
  megayak fair FPNets; every bench identity held out of both) -- an_xaudit.md's clean sim.
- Late rerank measured: fused list -> shipped list inside c19 = gl_fuse.rerank_multi z-fusion
  (GL_LAM 1.5, ICE_LAM 1.0; slot-preserving, same-formula groups, min_covered 2).
- helped = truth rank improved, hurt = worsened (metric-aware ranks, cross-checked vs sim_ranks.csv).
- Split: md5(mid) parity fit/test (same split as an_xaudit.md; 107/127).
- Primary unused signal (preregistered): engine-1 top1-top2 score gap from FPNet A (f_fz), the base-list
  engine -- a different engine from the rerank's GLACIER/ICEBERG. Direction and threshold chosen ON THE
  FIT HALF ONLY from a preregistered grid {median, tertiles} x {<=, >}, by hurt-vs-helped AUC among
  rank-changed molecules; then frozen for the test half.
- Public gate: the two reproducible parts of the 0.524 gate (lib_max < 0.825 AND positive-mode-only).
  The third part (the external-library stage left rank 1 alone) has no analog in this pipeline.
- Metrics per gate: separation (2x2 + AUC), undo-arm W/L/T, rank-1 wins/losses, dMRR@25 with paired
  bootstrap 95% CI (10,000 resamples, numpy.random.default_rng(0), molecule-level).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from an_gate_feats import build, rr

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
RNG = lambda: np.random.default_rng(0)


def boot_ci(d, rng=None):
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n == 0:
        return (0.0, 0.0, 0.0)
    rng = rng or RNG()
    idx = rng.integers(0, n, size=(10000, n))
    boots = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def auc(x, y):
    """Mann-Whitney AUC of signal x for class y (1 = hurt)."""
    x = np.asarray(x, float); y = np.asarray(y, int)
    pos, neg = x[y == 1], x[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return (gt + 0.5 * eq) / (len(pos) * len(neg))


def auc_diff_ci(df, col_a, col_b, rng):
    """Paired bootstrap CI for AUC(a) - AUC(b) among changed molecules."""
    d = df[df.changed]
    x_a, x_b, y = d[col_a].values, d[col_b].values, d.hurt.values.astype(int)
    n = len(d)
    diffs = []
    for _ in range(10000):
        idx = rng.integers(0, n, n)
        diffs.append(auc(x_a[idx], y[idx]) - auc(x_b[idx], y[idx]))
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def gate_eval(df, mask, label):
    """Undo arm: molecules in `mask` get their fused list back, others keep the shipped list."""
    arm = np.where(mask, df.d_undo, 0.0)
    mean, lo, hi = boot_ci(arm)
    sub = df[mask]
    win = int((sub.d_undo > 1e-12).sum()); loss = int((sub.d_undo < -1e-12).sum())
    r1_win = int(((sub.r_pre == 1) & (sub.r_post != 1)).sum())
    r1_loss = int(((sub.r_pre != 1) & (sub.r_post == 1)).sum())
    return dict(gate=label, n=int(mask.sum()), changed=int(sub.changed.sum()),
                helped=int(sub.helped.sum()), hurt=int(sub.hurt.sum()),
                W=win, L=loss, rank1_win=r1_win, rank1_loss=r1_loss,
                delta=round(mean, 5), lo=round(lo, 5), hi=round(hi, 5))


def main():
    df = build()
    fit, test = df[df.half == "fit"], df[df.half == "test"]
    ch_fit, ch_test = fit[fit.changed], test[test.changed]
    out = {"n": len(df), "n_fit": len(fit), "n_test": len(test),
           "helped": int(df.helped.sum()), "hurt": int(df.hurt.sum()),
           "ship_mrr": round(float(rr(df.ship_rank).mean()), 5),
           "fused_mrr": round(float(rr(df.r_pre).mean()), 5),
           "rerank_dmrr": round(float(df.d_rerank.mean()), 5)}
    print(json.dumps(out, indent=1))

    # ---- oracle for scale: undo exactly the hurt molecules
    print("\nORACLE (undo exactly the hurt molecules):")
    print(json.dumps(gate_eval(df, df.hurt, "oracle=22 hurt"), indent=1))

    # ---- public gate (reproducible parts; fixed by the 0.524 authors, not fitted)
    df["pub_lib"] = df.lib_max < 0.825
    df["pub_pos"] = df.positive_only
    df["pub"] = df.pub_lib & df.pub_pos
    pub, pub_lib, pub_pos = df.pub, df.pub_lib, df.pub_pos

    # ---- primary unused signal FAMILY: "top1-top2 score gap from a different engine" (the task's own
    # example), instantiated two ways from engine-1: f_fz (FPNet A raw score) and old_score (the shipped
    # engine-1 ranker). The FIT HALF arbitrates the instantiation + direction + threshold; test half frozen.
    grid = []
    for col in ("fz_gap", "old_gap"):
        qs = np.quantile(ch_fit[col], [1 / 3, 1 / 2, 2 / 3])
        for tau in qs:
            for direction in ("le", "gt"):
                m = (ch_fit[col] <= tau) if direction == "le" else (ch_fit[col] > tau)
                grid.append((auc(m.astype(int), ch_fit.hurt), direction, float(tau), col))
    grid.sort(reverse=True)
    best_auc, best_dir, best_tau, best_col = grid[0]
    print(f"\nPRIMARY fit-half grid (changed n={len(ch_fit)}, hurt={int(ch_fit.hurt.sum())}):")
    for a, d_, t, c in grid:
        print(f"  {c:8s} {'<=' if d_ == 'le' else '>'} {t:.4f}  fitAUC {a:.3f}")
    print(f"FROZEN primary gate: {best_col} {'<=' if best_dir == 'le' else '>'} {best_tau:.4f} (fit AUC {best_auc:.3f})")
    out["primary"] = dict(signal=best_col, direction=best_dir, tau=round(best_tau, 4), fit_auc=round(best_auc, 4))

    pg = df[best_col]
    gap_gate = (pg <= best_tau) if best_dir == "le" else (pg > best_tau)

    # ---- secondary unused signals, thresholds fixed on the fit half by the same rule
    secondary = {}
    specs = [
        ("old_gap", "old-ranker top1-top2 gap (variant of primary)"),
        ("top_form_n", "formula crowding: modal-formula count in fused top-25"),
        ("n_cand", "candidate-list size (fused list length)"),
        ("mass_da", "precursor mass (Da)"),
    ]
    for col, desc in specs:
        qs = np.quantile(ch_fit[col].dropna(), [1 / 3, 1 / 2, 2 / 3])
        best = max(
            (auc((ch_fit[col] <= t).astype(int) if d_ == "le" else (ch_fit[col] > t).astype(int), ch_fit.hurt),
             d_, float(t)) for t in qs for d_ in ("le", "gt"))
        a, d_, t = best
        secondary[col] = dict(desc=desc, direction=d_, tau=round(t, 4), fit_auc=round(a, 4),
                              mask=((df[col] <= t) if d_ == "le" else (df[col] > t)))
        print(f"secondary {col:12s} {'<=' if d_ == 'le' else '>'} {t:10.4f}  fitAUC {a:.3f}  ({desc})")

    # binary unused signals (no threshold to fit)
    secondary["has_mh"] = dict(desc="query has an [M+H]+ spectrum", direction="gt", tau=0.5,
                               fit_auc=round(auc(ch_fit.has_mh.astype(int), ch_fit.hurt), 4),
                               mask=df.has_mh)
    secondary["is_tims"] = dict(desc="dominant instrument is timsTOF (untransferable: hidden test is timsTOF only)",
                                direction="gt", tau=0.5, fit_auc=round(auc(ch_fit.is_tims.astype(int), ch_fit.hurt), 4),
                                mask=df.is_tims)
    for k, v in secondary.items():
        print(f"  binary/continuous fit AUC {k:12s} {v['fit_auc']}")
    # public-part fit AUCs for the same table (among changed molecules, like every other AUC here)
    for nm in ("pub_lib", "pub_pos", "pub"):
        print(f"  public-part fit AUC {nm}: {auc(df.loc[ch_fit.index, nm].astype(int), ch_fit.hurt):.3f}"
              f"  test AUC: {auc(df.loc[ch_test.index, nm].astype(int), ch_test.hurt):.3f}")

    # ---- continuous AUCs (no threshold) among changed molecules, with paired diff vs the public reproducible gate
    rng = RNG()
    print("\nContinuous-signal AUC for hurt-vs-helped (changed molecules):")
    aucs = {}
    ch_all = df[df.changed]
    for col in ("fz_gap", "old_gap", "gl_gap", "mass_da", "n_cand", "top_form_n"):
        a_all, a_fit, a_test = auc(ch_all[col], ch_all.hurt), auc(ch_fit[col], ch_fit.hurt), auc(ch_test[col], ch_test.hurt)
        aucs[col] = dict(all=round(float(a_all), 3), fit=round(float(a_fit), 3), test=round(float(a_test), 3))
        print(f"  {col:12s} all {a_all:.3f}  fit {a_fit:.3f}  test {a_test:.3f}")
    for nm, m in (("pub_lib", pub_lib), ("pub_pos", pub_pos), ("pub", pub)):
        a_fit = auc(m[ch_fit.index].astype(int), ch_fit.hurt)
        a_test = auc(m[ch_test.index].astype(int), ch_test.hurt)
        aucs[nm] = dict(fit=round(float(a_fit), 3), test=round(float(a_test), 3))
        print(f"  {nm:12s} fit {a_fit:.3f}  test {a_test:.3f}")
    out["aucs"] = aucs

    # paired AUC difference: primary fz_gap vs the public-gate parts on changed molecules
    for nm in ("pub_lib", "pub_pos"):
        d_in = df[df.changed]
        rng = RNG()
        mean, lo, hi = auc_diff_ci(d_in, "fz_gap", nm, rng)
        out[f"aucdiff_fz_vs_{nm}"] = dict(mean=round(mean, 3), lo=round(lo, 3), hi=round(hi, 3))
        print(f"paired AUC diff fz_gap - {nm}: {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    # ---- frozen test-half intervention table
    print("\nUNDO ARM (restore the fused list inside the gate; shipped list elsewhere):")
    gates = [("public 0.524 reproducible (lib<0.825 & positive-only)", pub),
             ("  part: lib_max < 0.825", pub_lib),
             ("  part: positive-mode only", pub_pos),
             (f"PRIMARY {best_col} {'<=' if best_dir == 'le' else '>'} {best_tau:.3f}", gap_gate)]
    # the non-chosen instantiation of the gap family, frozen at its own fit-half optimum, for transparency
    other = "old_gap" if best_col == "fz_gap" else "fz_gap"
    oc = [g for g in grid if g[3] == other][0]
    oa, od, ot, _ = oc
    ogate = (df[other] <= ot) if od == "le" else (df[other] > ot)
    gates.append((f"  variant {other} {'<=' if od == 'le' else '>'} {ot:.3f} (fitAUC {oa:.2f})", ogate))
    gates += [(f"secondary {k}", v["mask"]) for k, v in secondary.items()]
    gates += [("ORACLE (the 22 hurt)", df.hurt), ("EVERYWHERE (undo all)", pd.Series(True, index=df.index))]
    rows = []
    for label, m in gates:
        for half, d in (("all", df), ("test", test)):
            mm = m[d.index]
            r = gate_eval(d, mm, label)
            r["half"] = half
            rows.append(r)
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(res[res.half == "test"].drop(columns=["half"]).to_string(index=False))
    print()
    print(res[res.half == "all"].drop(columns=["half"]).to_string(index=False))
    out["undo_arm"] = res.to_dict(orient="records")

    # the same for the RERANK-ONLY-IN-GATE arm (mirror), test half only, main gates
    print("\nMIRROR arm (rerank only inside the gate = ship outside unchanged, fused inside... i.e. keep shipped inside G, fused outside):")
    rows2 = []
    for label, m in gates[:4]:
        mm = ~m  # fused outside G
        arm = np.where(mm, df.d_undo, 0.0)
        r = dict(gate=f"NOT({label})", n=int((~mm).sum()), W=int((df[mm].d_undo > 1e-12).sum()),
                 L=int((df[mm].d_undo < -1e-12).sum()))
        mean, lo, hi = boot_ci(arm)
        r.update(delta=round(mean, 5), lo=round(lo, 5), hi=round(hi, 5))
        rows2.append(r)
    res2 = pd.DataFrame(rows2)
    print(res2.to_string(index=False))

    (W / "an_gate_main.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("\nsaved", W / "an_gate_main.json")


if __name__ == "__main__":
    main()

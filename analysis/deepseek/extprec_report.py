"""Tables for analysis/deepseek/extprec.md from the extprec_rows_*.csv produced by extprec.py."""
import json, os
import numpy as np
import pandas as pd

OUT = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek"
BANDS = [(0.90, 1.01, "[0.90,1]"), (0.80, 0.90, "[0.80,0.90)"), (0.78, 0.80, "[0.78,0.80)"),
         (0.75, 0.78, "[0.75,0.78)"), (0.72, 0.75, "[0.72,0.75)"), (0.65, 0.72, "[0.65,0.72)")]
TAUS = [0.95, 0.92, 0.90, 0.88, 0.85, 0.82, 0.80, 0.78, 0.75, 0.72, 0.65]
BASE = 0.44


def load(name, tag=""):
    df = pd.read_csv(os.path.join(OUT, f"extprec_rows_{(tag + '_') if tag else ''}{name}.csv"))
    for c in ("mass_pass", "correct", "val_split", "truth_in_lib", "truth_in_lib_raw"):
        df[c] = df[c].fillna(False).astype(bool)
    return df


def np_keyset():
    """COCONUT 2026-10 + LOTUS InChIKey-14 sets: proxy for 'the hidden test is natural products'."""
    c = pd.read_parquet(r"C:/Users/adity/Downloads/Enveda/ext/yangkuangou__coconut-2026-10-casmi26-keys/"
                        r"coconut_casmi26_keys.parquet", columns=["official_key14"])
    l = pd.read_parquet(r"C:/Users/adity/Downloads/Enveda/ext/lotus/lotus_ik14_counts.parquet")
    return set(c.official_key14.astype(str).str[:14]) | set(l.index.astype(str).str[:14])


def auc(pos, neg):
    """P(cos_correct > cos_wrong); ties count 0.5."""
    if not len(pos) or not len(neg):
        return float('nan')
    allv = np.concatenate([pos, neg])
    order = allv.argsort()
    ranks = np.empty(len(allv), float)
    ranks[order] = np.arange(1, len(allv) + 1)
    # average ranks for ties
    s = pd.Series(allv).rank(method='average').values
    return float((s[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    import sys
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    out = {}
    for name in ("base", "floor", "linear"):
        df = load(name, tag)
        hp = df[df.mass_pass]
        rows = []
        for lo, hi, lab in BANDS:
            b = hp[(hp.best_cos >= lo) & (hp.best_cos < hi)]
            bv = b[b.val_split]
            rows.append(dict(band=lab, n=len(b), correct=int(b.correct.sum()),
                             prec=b.correct.mean() if len(b) else np.nan,
                             mol_share=len(b) / len(df),
                             truth_in_lib=b.truth_in_lib.mean() if len(b) else np.nan,
                             val_n=len(bv), val_correct=int(bv.correct.sum())))
        cum = []
        r0 = float(df.truth_in_lib.mean())
        for tau in TAUS:
            h = hp[hp.best_cos >= tau]
            hv = h[h.val_split]
            p = h.correct.mean() if len(h) else np.nan
            X, Y = int(h.correct.sum()), int(len(h) - h.correct.sum())
            gbr = {r: round((X * r / r0 - BASE * (X * r / r0 + Y)) / len(df), 4) for r in (r0, 0.05, 0.10, 0.20)}
            cum.append(dict(tau=tau, n=len(h), correct=int(h.correct.sum()), prec=p,
                            promoted_share=len(h) / len(df),
                            gain_per_promo=p - BASE if len(h) else np.nan,
                            gain_mrr_all=(len(h) / len(df)) * (p - BASE) if len(h) else np.nan,
                            gain_mrr_by_r=gbr,
                            val_n=len(hv), val_correct=int(hv.correct.sum()),
                            val_prec=hv.correct.mean() if len(hv) else np.nan))
        corr = hp[hp.correct].best_cos.values
        wrong = hp[~hp.correct].best_cos.values
        t2 = []
        for lo, hi in [(0.80, 0.85), (0.78, 0.85), (0.75, 0.80), (0.72, 0.80), (0.65, 0.72)]:
            b = hp[(hp.best_cos >= lo) & (hp.best_cos < hi)]
            p = b.correct.mean() if len(b) else np.nan
            t2.append(dict(band=f"[{lo:.2f},{hi:.2f})", n=len(b), correct=int(b.correct.sum()), prec=p,
                           hedge_gain_per=(p * (0.5 - BASE)) if len(b) else np.nan,
                           hedge_gain_all=(len(b) / len(df)) * (p * (0.5 - BASE)) if len(b) else np.nan))
        # extrapolation: precision if the library covered a larger share of truths.
        #   correct hits scale with the truth-in-library rate (every correct hit needs its spectrum in the library);
        #   decoy hits do not. p(r) = (X*r/r0) / (X*r/r0 + Y)
        r0 = float(df.truth_in_lib.mean())
        for b in rows:
            X, Y = b['correct'], b['n'] - b['correct']
            b['prec_if_r'] = {r: round((X * r / r0) / (X * r / r0 + Y), 3) if b['n'] else None
                              for r in (r0, 0.05, 0.10, 0.20)}
        out[name] = dict(
            n_mol=len(df), n_hit=len(hp), n_correct=int(hp.correct.sum()),
            prec_all=hp.correct.mean(),
            truth_in_lib=df.truth_in_lib.mean(), truth_in_lib_raw=df.truth_in_lib_raw.mean(),
            bands=rows, cum=cum, tier2=t2,
            cos_correct_med=float(np.median(corr)), cos_wrong_med=float(np.median(wrong)),
            auc=auc(corr, wrong),
            n_miss_massgate=int(((df.hit_smi != '') & (~df.mass_pass)).sum()),
            n_val=int(df.val_split.sum()),
            val_truth_in_lib=df[df.val_split].truth_in_lib.mean(),
            n_hit_noval=len(hp[~hp.val_split]), n_correct_noval=int(hp[~hp.val_split].correct.sum()),
        )
        if name == "base":
            npk = np_keyset()
            isnp = df.ik.isin(npk)
            out[name]["np"] = dict(n=int(isnp.sum()), share=float(isnp.mean()),
                                   truth_in_lib=float(df[isnp].truth_in_lib.mean()) if isnp.any() else None,
                                   truth_in_lib_nonnp=float(df[~isnp].truth_in_lib.mean()) if (~isnp).any() else None,
                                   n_hit=int((isnp & df.mass_pass).sum()),
                                   n_correct=int((isnp & df.correct).sum()))
    json.dump(out, open(os.path.join(OUT, f"extprec_tables{('_' + tag) if tag else ''}.json"), "w"),
              indent=1, default=float)

    for name, d in out.items():
        print(f"\n=== {name}: hits {d['n_hit']}/{d['n_mol']}, correct {d['n_correct']}, "
              f"prec {d['prec_all']:.3f}, truth_in_lib {d['truth_in_lib']:.3f}, AUC {d['auc']:.3f}, "
              f"cos_correct {d['cos_correct_med']:.3f} vs wrong {d['cos_wrong_med']:.3f}")
        print("band           n  corr  prec   mols%  truth_in_lib   val(n/corr)")
        for r in d['bands']:
            print(f"{r['band']:<12} {r['n']:>3} {r['correct']:>5}  {r['prec']:.3f}  "
                  f"{100*r['mol_share']:>5.2f}  {r['truth_in_lib']:.3f}        {r['val_n']}/{r['val_correct']}")
            pr = " ".join(f"r={k*100:.1f}%:{v}" for k, v in r['prec_if_r'].items())
            print(f"             prec if truth-in-lib  {pr}")
        print("tau    n  corr  prec  promo%  gain/promo  MRR_all   MRR_all if r=1.4/5/10/20%   val(n/corr/prec)")
        for c in d['cum']:
            g = "  ".join(f"{v:+.4f}" for v in c['gain_mrr_by_r'].values())
            print(f"{c['tau']:.2f} {c['n']:>4} {c['correct']:>5}  {c['prec']:.3f} "
                  f"{100*c['promoted_share']:>6.2f}  {c['gain_per_promo']:>+9.3f}  "
                  f"{c['gain_mrr_all']:>+8.4f}   {g}   "
                  f"{c['val_n']}/{c['val_correct']}/{c['val_prec']:.3f}")
        if 'np' in d:
            print("NP subset:", d['np'])
        print("tier-2 hedges (placed at rank 2, rank 1 untouched): value = prec*(0.5-0.44)")
        for t in d['tier2']:
            print(f"  {t['band']:<13} n={t['n']:>4} corr={t['correct']:>4} prec={t['prec']:.3f} "
                  f"gain/hedge={t['hedge_gain_per']:>+.4f}  gain all={t['hedge_gain_all']:>+.4f}")


if __name__ == "__main__":
    main()

"""AN_SWAP: does the GLACIER rank-2 -> rank-1 swap hold on molecules GLACIER never saw?

Rule (from analysis/outside/antigravity.md idea 1, verified in antigravity_check.md on v69-fair):
swap fused rank 1 and rank 2 iff (gl[rank2] - gl[rank1] > margin) AND engine-1 rank of rank2 <
engine-1 rank of rank1.

Bench: work/r1bench/bench_npc.json = 1016 MassSpecGym-TRAIN-FREE NP molecules (sanpier holdout),
truth + popular + look-alike rivals; scores: neural FPNet (scores_neural_best_validation_model_npc.json),
GLACIER stock + ftA (scores_glacier_{stock,ftA}_bench_npc.json). GLACIER covered 655/1016 molecules.

Protocol (preregistered before the fit half was looked at):
- Composite that defines rank1/rank2 = the project's shipped blend on this bench, verified to reproduce
  HANDOFF.md's numbers (nn+gl+pop MRR 0.649 stock / 0.663 ftA, gl alone 0.509 / 0.552):
  fused = z(sc) + 1.0*z(gl) + 1.0*z(pop) within molecule (judge.py convention: missing gl -> min of the
  molecule's present values; molecule needs >= 2 candidates and a truth).
- engine-1 preference (the v_rank analog) = rank by the neural forward score sc alone (pop is part of the
  fused blend but not of engine-1; sensitivity: sc+pop).
- Split: md5(mid) parity fit/test (an_gate_main convention). Margin grid {0, .01, .02, .03, .05, .08,
  .10, .15} frozen on the FIT half by: among margins with fit-half precision W/(W+L) >= 0.75, pick max
  fit dMRR, tie -> smallest margin; if none qualifies, pick max fit dMRR outright (flagged).
- Metrics: fires, W (truth 2->1), L (truth 1->2), dMRR = mean per-molecule delta over the GL-covered
  population, paired bootstrap 95% CI (10,000 resamples, numpy rng(0), molecule level) on the TEST half.
- Weak group (0.524 notebook gate, frozen): lib_max analog = max neural COSINE (scores index 0, the
  query-candidate spectrum cosine, same 0-1 scale as the notebook's library_max) in the molecule
  < 0.825 AND all spectra positive-mode. Reported separately (the board gained +0.003 by UNdoing
  ICE+GL there). NOTE: max neural sc (index 2) is on a different scale (median 6.6) and is NOT used.
- GL tags: stock vs ftA (the deployed ftA choice).
"""
import hashlib
import json
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"C:/Users/adity/Downloads/Enveda"
D = f"{ROOT}/work/r1bench"
GRID = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15]
MIN_PREC = 0.75


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def half_of(mid):
    return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"


def boot_ci(d, rng):
    d = np.asarray(d, float)
    n = len(d)
    idx = rng.integers(0, n, size=(10000, n))
    boots = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    bench = json.load(open(f"{D}/bench_npc.json"))
    nn = json.load(open(f"{D}/scores_neural_best_validation_model_npc.json"))

    # ---- sanity: MSG-train-free truths, one truth per molecule, truth scored by nn
    import pandas as pd
    msg = pd.read_csv(f"{ROOT}/ext/massspecgym/MassSpecGym.tsv", sep="\t", usecols=["inchikey", "fold"])
    msg_train = set(msg.inchikey.str[:14][msg.fold == "train"])
    tr_keys = [m["key"] for m in bench]
    n_msg = sum(k in msg_train for k in tr_keys)
    print(f"sanity: {len(bench)} molecules | truths in MSG train fold: {n_msg} | "
          f"truths in MSG at all: {sum(k in set(msg.inchikey.str[:14]) for k in tr_keys)} | "
          f"1 truth/mol: {all(sum(c['truth'] for c in m['cands']) == 1 for m in bench)}")

    out = {}
    for tag in ("stock", "ftA"):
        gl = json.load(open(f"{D}/scores_glacier_{tag}_bench_npc.json"))
        rows = []
        for m in bench:
            s = nn.get(m["mid"])
            if not s:
                continue
            gm = gl.get(m["mid"]) or {}
            if not gm:
                continue
            cs = [c for c in m["cands"] if c["key"] in s]
            if len(cs) < 2 or not any(c["truth"] for c in cs):
                continue
            sc = np.array([s[c["key"]][2] for c in cs], float)
            cos = np.array([s[c["key"]][0] for c in cs], float)
            pop = np.array([c["pop"] for c in cs], float)
            glv = np.array([gm.get(c["smiles"], np.nan) for c in cs], float)
            if not np.isfinite(glv).any():
                continue
            glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)]))
            smis = [c["smiles"] for c in cs]
            truth_i = next(i for i, c in enumerate(cs) if c["truth"])
            fused = z(sc) + z(glf) + z(pop)
            # deterministic ranks: fused desc, ties by smiles; engine1 = sc desc, ties by smiles
            order_f = sorted(range(len(cs)), key=lambda i: (-fused[i], smis[i]))
            order_e = sorted(range(len(cs)), key=lambda i: (-sc[i], smis[i]))
            e_rank = {i: r for r, i in enumerate(order_e)}
            r1, r2 = order_f[0], order_f[1]
            lib_max = float(cos.max())
            pos_only = all(sp.get("mode") == "positive" for sp in m["spectra"])
            rows.append(dict(
                mid=m["mid"], half=half_of(m["mid"]), n=len(cs),
                r1=r1, r2=r2, gl1=float(glv[r1]), gl2=float(glv[r2]),  # nan if unscored
                e1=int(e_rank[r1]), e2=int(e_rank[r2]),
                truth_at1=(r1 == truth_i), truth_at2=(r2 == truth_i),
                lib_max=lib_max, pos_only=pos_only, weak=(lib_max < 0.825 and pos_only),
            ))
        print(f"\n===== GL tag {tag}: GL-covered population n={len(rows)} "
              f"(fit {sum(r['half'] == 'fit' for r in rows)} / test {sum(r['half'] == 'test' for r in rows)}) =====")
        lm = np.array([r["lib_max"] for r in rows])
        qs = np.quantile(lm, [0.25, 0.5, 0.75])
        print(f"lib_max analog (max neural cosine): quartiles {qs.round(3).tolist()}, "
              f"share < 0.825: {(lm < 0.825).mean():.3f}")
        we = [r for r in rows if r["weak"]]
        print(f"weak group (lib_max<0.825 & positive-only): {len(we)} ({len(we)/len(rows):.1%})")

        # engine-1 preference flag per margin: e2 < e1 AND both top-2 gl finite AND margin met
        def fire(r, margin):
            if not (np.isfinite(r["gl1"]) and np.isfinite(r["gl2"])):
                return False
            return (r["gl2"] - r["gl1"] > margin) and (r["e2"] < r["e1"])

        def arm(rows_, margin):
            d = np.array([0.5 if (fire(r, margin) and r["truth_at2"])
                          else -0.5 if (fire(r, margin) and r["truth_at1"]) else 0.0
                          for r in rows_])
            f = [r for r in rows_ if fire(r, margin)]
            w = sum(1 for r in f if r["truth_at2"])
            l = sum(1 for r in f if r["truth_at1"])
            return d, len(f), w, l

        fit = [r for r in rows if r["half"] == "fit"]
        test = [r for r in rows if r["half"] == "test"]

        # ---- margin grid, frozen on the fit half
        grid_rows = []
        for mg in GRID:
            d, nf, w, l = arm(fit, mg)
            prec = w / (w + l) if (w + l) else np.nan
            grid_rows.append((float(d.mean()), nf, w, l, prec, mg))
        ok = [g for g in grid_rows if np.isfinite(g[4]) and g[4] >= MIN_PREC and g[1] > 0]
        if ok:
            best = max(ok, key=lambda g: (g[0], -g[5]))
            frozen_rule = "precision>=0.75 then max fit dMRR, tie -> smallest margin"
        else:
            best = max(grid_rows, key=lambda g: (g[0], -g[5]))
            frozen_rule = "NO margin met precision>=0.75; max fit dMRR (flagged)"
        print(f"\nmargin grid (fit half, n={len(fit)}):")
        for dmrr, nf, w, l, prec, mg in grid_rows:
            mark = "  <- FROZEN" if mg == best[5] else ""
            print(f"  margin {mg:4.2f}: fires {nf:3d}  W {w:3d}  L {l:3d}  prec "
                  f"{'nan' if np.isnan(prec) else f'{prec:.2f}'}  fit dMRR {dmrr:+.4f}{mark}")
        print(f"frozen margin {best[5]:.2f} ({frozen_rule})")

        # ---- test half: W/L, dMRR, bootstrap CI (also all-molecule arm)
        res = {}
        for name, rows_ in (("test", test), ("all", rows)):
            d, nf, w, l = arm(rows_, best[5])
            rng = np.random.default_rng(0)
            mean, lo, hi = boot_ci(d, rng)
            res[name] = dict(fires=nf, W=w, L=l, dMRR=round(mean, 5), lo=round(lo, 5), hi=round(hi, 5),
                             n=len(rows_))
            print(f"  {name:4s}: fires {nf}  W {w}  L {l}  dMRR {mean:+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]  (n={len(rows_)})")

        # ---- descriptive test-half curve: W/L at every margin (selection used only the fit half)
        print("  test-half curve over the grid:")
        for mg in GRID:
            d, nf, w, l = arm(test, mg)
            rng = np.random.default_rng(0)
            mean, lo, hi = boot_ci(d, rng)
            print(f"    margin {mg:4.2f}: fires {nf:3d}  W {w:3d}  L {l:3d}  dMRR {mean:+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]")

        # ---- margin-0 (the original antigravity rule, no tuning) on both halves
        for name, rows_ in (("test", test), ("all", rows)):
            d, nf, w, l = arm(rows_, 0.0)
            rng = np.random.default_rng(0)
            mean, lo, hi = boot_ci(d, rng)
            print(f"  margin 0.00 {name:4s}: fires {nf}  W {w}  L {l}  dMRR {mean:+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]")

        # ---- weak vs strong split at the frozen margin
        for name, rows_ in (("weak", [r for r in rows if r["weak"]]),
                            ("strong", [r for r in rows if not r["weak"]])):
            for half, sel in (("all", rows_), ("test", [r for r in rows_ if r["half"] == "test"])):
                d, nf, w, l = arm(sel, best[5])
                rng = np.random.default_rng(0)
                mean, lo, hi = boot_ci(d, rng)
                print(f"  {name:6s} {half:4s}: n {len(sel):4d}  fires {nf:3d}  W {w:3d}  L {l:3d}  "
                      f"dMRR {mean:+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]")

        # ---- sensitivity: engine-1 = sc+pop (its own frozen margin on the same fit half)
        for r in rows:
            pass
        # rebuild engine ranks with sc+pop
        rows2 = []
        for m in bench:
            s = nn.get(m["mid"])
            if not s:
                continue
            gm = gl.get(m["mid"]) or {}
            if not gm:
                continue
            cs = [c for c in m["cands"] if c["key"] in s]
            if len(cs) < 2 or not any(c["truth"] for c in cs):
                continue
            sc = np.array([s[c["key"]][2] for c in cs], float)
            pop = np.array([c["pop"] for c in cs], float)
            glv = np.array([gm.get(c["smiles"], np.nan) for c in cs], float)
            if not np.isfinite(glv).any():
                continue
            glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)]))
            smis = [c["smiles"] for c in cs]
            truth_i = next(i for i, c in enumerate(cs) if c["truth"])
            fused = z(sc) + z(glf) + z(pop)
            e_sc = z(sc) + z(pop)
            order_f = sorted(range(len(cs)), key=lambda i: (-fused[i], smis[i]))
            order_e = sorted(range(len(cs)), key=lambda i: (-e_sc[i], smis[i]))
            fused_rank = {i: r_ for r_, i in enumerate(order_f)}
            r1, r2 = order_f[0], order_f[1]
            rows2.append(dict(mid=m["mid"], half=half_of(m["mid"]),
                              gl1=float(glv[r1]), gl2=float(glv[r2]),
                              e1=int(order_e.index(r1)), e2=int(order_e.index(r2)),
                              truth_at1=(r1 == truth_i), truth_at2=(r2 == truth_i),
                              pos_only=all(sp.get("mode") == "positive" for sp in m["spectra"])))

        def fire2(r, margin):
            if not (np.isfinite(r["gl1"]) and np.isfinite(r["gl2"])):
                return False
            return (r["gl2"] - r["gl1"] > margin) and (r["e2"] < r["e1"])

        def arm2(rows_, margin):
            d = np.array([0.5 if (fire2(r, margin) and r["truth_at2"])
                          else -0.5 if (fire2(r, margin) and r["truth_at1"]) else 0.0 for r in rows_])
            f = [r for r in rows_ if fire2(r, margin)]
            return d, len(f), sum(1 for r in f if r["truth_at2"]), sum(1 for r in f if r["truth_at1"])

        fit2 = [r for r in rows2 if r["half"] == "fit"]
        g2 = []
        for mg in GRID:
            d, nf, w, l = arm2(fit2, mg)
            prec = w / (w + l) if (w + l) else np.nan
            g2.append((float(d.mean()), nf, w, l, prec, mg))
        ok2 = [g for g in g2 if np.isfinite(g[4]) and g[4] >= MIN_PREC and g[1] > 0]
        b2 = max(ok2 or g2, key=lambda g: (g[0], -g[5]))
        d, nf, w, l = arm2([r for r in rows2 if r["half"] == "test"], b2[5])
        rng = np.random.default_rng(0)
        mean, lo, hi = boot_ci(d, rng)
        print(f"  sensitivity engine1=sc+pop: frozen margin {b2[5]:.2f}  test: fires {nf}  W {w}  L {l}  "
              f"dMRR {mean:+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]")

        # ---- sensitivity: fused without pop (z(sc)+z(gl) only, mirrors gl_fuse's no-pop board fusion)
        rows3 = []
        for m in bench:
            s = nn.get(m["mid"])
            if not s:
                continue
            gm = gl.get(m["mid"]) or {}
            if not gm:
                continue
            cs = [c for c in m["cands"] if c["key"] in s]
            if len(cs) < 2 or not any(c["truth"] for c in cs):
                continue
            sc = np.array([s[c["key"]][2] for c in cs], float)
            glv = np.array([gm.get(c["smiles"], np.nan) for c in cs], float)
            if not np.isfinite(glv).any():
                continue
            glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)]))
            smis = [c["smiles"] for c in cs]
            truth_i = next(i for i, c in enumerate(cs) if c["truth"])
            fused = z(sc) + z(glf)
            order_f = sorted(range(len(cs)), key=lambda i: (-fused[i], smis[i]))
            order_e = sorted(range(len(cs)), key=lambda i: (-sc[i], smis[i]))
            r1, r2 = order_f[0], order_f[1]
            rows3.append(dict(mid=m["mid"], half=half_of(m["mid"]),
                              gl1=float(glv[r1]), gl2=float(glv[r2]),
                              e1=int(order_e.index(r1)), e2=int(order_e.index(r2)),
                              truth_at1=(r1 == truth_i), truth_at2=(r2 == truth_i)))

        def fire3(r, margin):
            if not (np.isfinite(r["gl1"]) and np.isfinite(r["gl2"])):
                return False
            return (r["gl2"] - r["gl1"] > margin) and (r["e2"] < r["e1"])

        def arm3(rows_, margin):
            d = np.array([0.5 if (fire3(r, margin) and r["truth_at2"])
                          else -0.5 if (fire3(r, margin) and r["truth_at1"]) else 0.0 for r in rows_])
            f = [r for r in rows_ if fire3(r, margin)]
            return d, len(f), sum(1 for r in f if r["truth_at2"]), sum(1 for r in f if r["truth_at1"])

        fit3 = [r for r in rows3 if r["half"] == "fit"]
        g3 = []
        for mg in GRID:
            d, nf, w, l = arm3(fit3, mg)
            prec = w / (w + l) if (w + l) else np.nan
            g3.append((float(d.mean()), nf, w, l, prec, mg))
        ok3 = [g for g in g3 if np.isfinite(g[4]) and g[4] >= MIN_PREC and g[1] > 0]
        b3 = max(ok3 or g3, key=lambda g: (g[0], -g[5]))
        d, nf, w, l = arm3([r for r in rows3 if r["half"] == "test"], b3[5])
        rng = np.random.default_rng(0)
        mean, lo, hi = boot_ci(d, rng)
        print(f"  sensitivity fused=no-pop (z(sc)+z(gl)): frozen margin {b3[5]:.2f}  test: fires {nf}  W {w}  L {l}  "
              f"dMRR {mean:+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]")

        out[tag] = dict(n=len(rows), frozen_margin=best[5], frozen_rule=frozen_rule,
                        grid=[dict(margin=g[5], fires=g[1], W=g[2], L=g[3],
                                   prec=None if np.isnan(g[4]) else round(g[4], 3),
                                   fit_dMRR=round(g[0], 5)) for g in grid_rows],
                        test=res["test"], all=res["all"],
                        weak_n=len([r for r in rows if r["weak"]]))
    json.dump(out, open(f"{ROOT}/analysis/deepseek/work/an_swap_main.json", "w"), indent=1)
    print("\nsaved analysis/deepseek/work/an_swap_main.json")


if __name__ == "__main__":
    main()

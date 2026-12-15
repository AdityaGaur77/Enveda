"""AN-PAIR step 1: build library-library training pairs and train the Tanimoto pair model.

For a sample of library molecules ("anchors") we replay the deployed retrieval exactly
(`library_raw_edges`, tau=0.15, top_m=100) against the same library, compute the AN-PAIR pair
features for every (anchor, candidate) pair, and label it with Morgan Tanimoto(anchor, candidate)
of the structures. The model learns a spectral-only map to structural similarity, which is what
the bench needs (the query structure is unknown at inference).

Hygiene:
  * the 100 bench query molecules and their sanpier / canonical tautomer keys never appear in a
    training pair (neither as anchor nor as candidate);
  * a candidate that is the anchor itself or its canonical tautomer is dropped, like the pool;
  * train/validation is a GROUP split on the anchor InChIKey-14 (unseen query molecules), the
    deployment analogue: the library is fixed, the query is new.

Run: py -3.14 -X utf8 analysis\\deepseek\\an_pair_train.py --anchors 900 --out an_pair_train.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from an_ret_candidates import nnet_ns, entropy_similarity, neutral_loss_cosine, peak_overlap  # noqa: E402
import an_pair_feats as pf  # noqa: E402

TAUT = {}


def taut_key(smi):
    """Canonical tautomer InChIKey-14, the re-key `analog_deployed.py` uses to drop the truth."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    s = str(smi)
    if s in TAUT:
        return TAUT[s]
    try:
        m = Chem.MolFromSmiles(s)
        Chem.RemoveStereochemistry(m)
        m = rdMolStandardize.TautomerEnumerator().Canonicalize(m)
        out = Chem.MolToInchiKey(m)[:14]
    except Exception:
        out = ""
    TAUT[s] = out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "data" / "train.parquet"))
    ap.add_argument("--anchors", type=int, default=900)
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--pool", type=int, default=100)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="an_pair_train.json")
    ap.add_argument("--model", default="an_pair_model.txt")
    args = ap.parse_args()

    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def get_fp(smi):
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return gen.GetFingerprintAsNumPy(m).astype(np.float64)

    t0 = time.time()
    ns = nnet_ns()
    ns["_NNET_MIN_FREE_GB"] = 0.3
    library, structures = ns["load_library"](Path(args.train))
    print("library", {a: int(len(library[a]["prec"])) for a in library}, "structures", len(structures),
          round(time.time() - t0, 1), "s", flush=True)

    pop = pd.read_parquet(WORK / "big_depth_population.parquet")
    bench = set(pop.key.astype(str)) | set(pop.sanpier_key.astype(str))
    bench |= {taut_key(structures[k]) for k in pop.key.astype(str) if structures.get(k)}
    bench.discard("")
    print("bench exclusions", len(bench), flush=True)

    rng = np.random.default_rng(args.seed)
    by_key = {}
    for adduct in library:
        lib = library[adduct]
        for j, ik in enumerate(lib["ik"].astype(str)):
            if ik in structures and ik not in bench:
                by_key.setdefault(ik, []).append((adduct, j))
    pool_keys = sorted(by_key)
    n_anchor = min(args.anchors, len(pool_keys))
    anchors = sorted(rng.choice(pool_keys, n_anchor, replace=False).tolist())
    print("anchors", len(anchors), "of", len(pool_keys), "eligible molecules", flush=True)

    spectra = {}
    for ik in anchors:
        for adduct, j in by_key[ik]:
            lib = library[adduct]
            lo, hi = int(lib["ptr"][j]), int(lib["ptr"][j + 1])
            spectra.setdefault(ik, {})[adduct] = (lib["bins"][lo:hi] / 100.0, lib["amp"][lo:hi],
                                                 float(lib["prec"][j]))
    raw = ns["library_raw_edges"](spectra, library, tau=args.tau)
    print("raw edges", len(raw), round(time.time() - t0, 1), "s", flush=True)

    best = {}
    for q, ik, adduct, cosine, matches, qprec, lprec, *_ in sorted(raw, key=lambda e: (e[0], e[1], e[2])):
        old = best.get((q, ik))
        if old is None or cosine > old[0]:
            best[(q, ik)] = (float(cosine), int(matches), adduct, float(qprec), float(lprec))
    per = {}
    for (q, ik), v in best.items():
        if ik == q:
            continue
        per.setdefault(q, []).append((ik,) + v)

    pos = {a: {str(k): i for i, k in enumerate(library[a]["ik"])} for a in library}
    rows = []
    t_feat = 0.0
    n_drop = dict(self_=0, bench=0, taut=0)
    for q, cands in per.items():
        cands.sort(key=lambda e: (-e[1], e[0]))
        qt = taut_key(structures[q])
        kept = 0
        for ik, cos, matches, adduct, qprec, lprec in cands:
            if ik in bench or ik == q:
                n_drop["bench" if ik != q else "self_"] += 1
                continue
            smi = structures.get(ik)
            if not smi:
                continue
            if qt and taut_key(smi) == qt:
                n_drop["taut"] += 1
                continue
            j = pos[adduct].get(ik)
            qspec = spectra.get(q, {}).get(adduct)
            if j is None or qspec is None:
                continue
            lo, hi = int(library[adduct]["ptr"][j]), int(library[adduct]["ptr"][j + 1])
            lmz = library[adduct]["bins"][lo:hi] / 100.0
            lamp = library[adduct]["amp"][lo:hi]
            qmz, qamp = np.asarray(qspec[0]), np.asarray(qspec[1])
            tf = time.time()
            ent = entropy_similarity(qmz, qamp, lmz, lamp)
            nl = neutral_loss_cosine(qmz, qamp, qprec, lmz, lamp, lprec)
            jac = peak_overlap(qmz, lmz)
            f = pf.finalize(pf.pair_features(qmz, qamp, qprec, lmz, lamp, lprec, cos, matches),
                            ent, nl, jac)
            t_feat += time.time() - tf
            rows.append((q, ik, f))
            kept += 1
            if kept >= args.pool:
                break
    print("pairs", len(rows), "queries", len(per), "dropped", n_drop,
          "feature secs", round(t_feat, 1), flush=True)

    need = sorted({r[0] for r in rows} | {r[1] for r in rows})
    fps = {}
    for k in need:
        v = get_fp(structures[k]) if structures.get(k) else None
        if v is not None:
            fps[k] = v
    print("fingerprints", len(fps), "of", len(need), flush=True)

    X, y, qk = [], [], []
    for q, ik, f in rows:
        a, b = fps.get(q), fps.get(ik)
        if a is None or b is None:
            continue
        inter = float(a @ b)
        y.append(inter / (float(a.sum()) + float(b.sum()) - inter + 1e-9))
        X.append(pf.to_vector(f))
        qk.append(q)
    X = np.stack(X)
    y = np.asarray(y, np.float32)
    qk = np.asarray(qk)
    print("matrix", X.shape, "label q10/50/90/99", np.round(np.quantile(y, [.1, .5, .9, .99]), 3).tolist(),
          "frac>0.8", round(float((y > 0.8).mean()), 4), flush=True)

    keys = sorted(set(qk.tolist()))
    rng2 = np.random.default_rng(args.seed + 1)
    n_val = max(30, int(round(args.val_frac * len(keys))))
    n_val = min(n_val, max(1, len(keys) - 1))
    val_keys = set(rng2.choice(keys, n_val, replace=False).tolist())
    tr = np.asarray([k not in val_keys for k in qk])
    va = ~tr
    print("split: train pairs", int(tr.sum()), "val pairs", int(va.sum()), "val anchors", len(val_keys),
          flush=True)

    import lightgbm as lgb
    dtr = lgb.Dataset(X[tr], label=y[tr], feature_name=list(pf.FEATS), free_raw_data=False)
    dva = lgb.Dataset(X[va], label=y[va], reference=dtr, feature_name=list(pf.FEATS), free_raw_data=False)
    params = dict(objective="regression", metric="l2", learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=40, feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                  lambda_l2=1.0, num_threads=4, verbosity=-1, seed=args.seed)
    tfit = time.time()
    model = lgb.train(params, dtr, num_boost_round=1200, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)])
    fit_s = time.time() - tfit
    pv = model.predict(X[va], num_iteration=model.best_iteration)
    from scipy.stats import spearmanr
    rho = float(spearmanr(pv, y[va]).statistic)
    mae = float(np.abs(pv - y[va]).mean())
    print("fit", round(fit_s, 1), "s best_iter", model.best_iteration,
          "val spearman", round(rho, 4), "MAE", round(mae, 4), flush=True)

    g2v = {int(g): j for j, g in enumerate(np.flatnonzero(va))}
    idx_by_q = {}
    for i, k in enumerate(qk):
        if k in val_keys:
            idx_by_q.setdefault(k, []).append(i)
    proxy = []
    for k, ii in idx_by_q.items():
        ii = np.asarray(ii)
        if len(ii) < 6:
            continue
        vloc = np.asarray([g2v[int(i)] for i in ii])
        tt = y[ii]
        pred = pv[vloc]
        cos = X[ii, pf.FEATS.index("modcos")]
        op = np.argsort(-pred)[:5]
        oc = np.argsort(-cos)[:5]
        proxy.append(dict(key=k, n=len(ii), tt_pred=float(tt[op].mean()), tt_cos=float(tt[oc].mean()),
                          tt_best=float(tt.max()), hit_pred=float(tt[op].max()), hit_cos=float(tt[oc].max())))
    proxy = pd.DataFrame(proxy)
    print("selection proxy anchors", len(proxy))
    if len(proxy):
        print(proxy[["tt_pred", "tt_cos", "tt_best", "hit_pred", "hit_cos"]].mean().round(3).to_dict(),
              "pred better", int((proxy.tt_pred > proxy.tt_cos).sum()),
              "worse", int((proxy.tt_pred < proxy.tt_cos).sum()), flush=True)

    model.save_model(str(WORK / args.model))
    imp = sorted(zip(pf.FEATS, model.feature_importance("gain")), key=lambda x: -x[1])
    payload = dict(anchors=len(anchors), pairs=int(len(y)), train_pairs=int(tr.sum()),
                   val_pairs=int(va.sum()), val_anchors=len(val_keys), spearman=rho, mae=mae,
                   best_iter=model.best_iteration, fit_secs=fit_s,
                   model_bytes=int((WORK / args.model).stat().st_size),
                   label_quantiles=np.quantile(y, [.1, .5, .9, .99]).tolist(),
                   selection_proxy=proxy.mean(numeric_only=True).round(4).to_dict() if len(proxy) else {},
                   proxy_pred_better=int((proxy.tt_pred > proxy.tt_cos).sum()) if len(proxy) else 0,
                   proxy_pred_worse=int((proxy.tt_pred < proxy.tt_cos).sum()) if len(proxy) else 0,
                   importance=[[a, int(b)] for a, b in imp[:12]], tau=args.tau)
    (WORK / args.out).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps(payload, indent=1))
    print("wall", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()

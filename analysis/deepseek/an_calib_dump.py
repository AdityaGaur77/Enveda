"""AN-CALIB step 1: neighbours-as-calibrators bench dump (instrument B, SIM bench).

Population: the an_hedge instrument-B dump (348 v66-SIM rows, 307 with the shipped overlay; lists =
merged25, identity = f47 metric keys). Calibrator pool = every row with a truth (348); rule
population = rows with n_new >= 1 (the deployed analog cell's own population).

Spectral neighbours = query-query modified cosine among bench molecules, computed with the
notebook's own build_spectra / modified_cosine (cell 17 of kaggle/p514-kz/casmi26-p514-kz.ipynb),
max over shared adducts, matches >= 6, edge recorded at cos >= 0.50; the DEPLOYED edge rule
(build_graph) is cos >= 0.60 -- the pipeline's own test-test graph threshold, not tuned here.
Leave-one-out is structural: no self edges; neighbours whose truth metric equals the query's are
dropped (identity convention).

Per molecule emits: ids25/smiles25/kinds/truth_rank (from the hedge dump), r1/r2/truth formulas
(RDKit composition), e12 = delta(r2-r1) and e1t = delta(truth-r1) as signed element-count strings,
tan12, tan1t, rank_rows features of r1 and r2 when they are base rows, edges, and neighbour error
stats at the deployed threshold.

Run: py -3.14 -X utf8 analysis/deepseek/an_calib_dump.py --workers 8
"""
import argparse
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
COS_MIN = 0.50       # record edges at/above this; deployed graph rule is 0.60
MATCH_MIN = 6        # build_graph's own rule
TAU_DEPLOYED = 0.60  # build_graph's own threshold (pre-registered)
_ST = {}
_G = {}

sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
from f47 import canonicalize_smiles_to_ik14  # noqa: E402


def notebook_nnet():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cell = next("".join(c["source"]) for c in nb["cells"] if "def build_spectra" in "".join(c["source"]))
    head = cell.split("\ndef run(")[0]
    ns = {"__name__": "nnet_cell"}
    exec(compile(head, "<nnet-cell>", "exec"), ns)
    return ns


def _init(spectra=None):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    _ST["Chem"] = Chem
    _ST["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    if "ns" not in _ST:
        _ST["ns"] = notebook_nnet()
        _ST["ns"]["_NNET_MIN_FREE_GB"] = 0.05
    if spectra is not None:
        _G["spectra"] = spectra


def formula_of(smi):
    """Signed element-count dict of a molecule, or None."""
    from rdkit.Chem import rdMolDescriptors
    Chem = _ST["Chem"]
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    f = rdMolDescriptors.CalcMolFormula(m)
    d, num, el = {}, "", ""
    for ch in f:
        if ch.isalpha():
            if el:
                d[el] = d.get(el, 0) + (int(num) if num else 1)
            el, num = (ch if not ch.islower() else el + ch), ""
        else:
            num += ch
    if el:
        d[el] = d.get(el, 0) + (int(num) if num else 1)
    return d


def delta_str(a, b):
    """Signed composition delta b - a as a canonical string ('' when equal)."""
    if a is None or b is None:
        return None
    keys = sorted(set(a) | set(b))
    parts = []
    for k in keys:
        v = b.get(k, 0) - a.get(k, 0)
        if v:
            parts.append(f"{k}{v:+d}")
    return ",".join(parts)


def cos_pair(args):
    """(keyA, keyB) -> ((a, b), best-edge) over shared adducts. Spectra come from _G."""
    a, b = args
    spectra = _G["spectra"]
    best = None
    for adduct in sorted(set(spectra.get(a, {})) & set(spectra.get(b, {}))):
        cosine, matches = _ST["ns"]["modified_cosine"](spectra[a][adduct], spectra[b][adduct])
        if matches >= MATCH_MIN and cosine >= COS_MIN and (best is None or cosine > best[0]):
            best = (float(cosine), int(matches), str(adduct))
    return (a, b), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="an_calib_b.json")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()

    # ---- bench rows from the hedge dump (lists + truth) ----
    d = json.load(open(W / "an_hedge_b_warm.json", encoding="utf-8"))
    rows = d["rows"]
    st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
    st["mid"] = st.mid.astype(str)
    truth_smi = {m: s for m, s in st.drop_duplicates("mid").set_index("mid").smiles.items()}

    # ---- rank_rows features (base candidates) ----
    feats = {}
    for k in range(3):
        rk = pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet")
        rk = rk[rk.final_rank <= 25]
        for mid, g in rk.groupby("mid"):
            for r in g.itertuples(index=False):
                feats.setdefault(str(mid), {})[str(r.smiles)] = dict(
                    formula=str(r.formula), fused_rank=int(r.fused_rank), fused_score=float(r.fused_score),
                    v_rank=int(r.v_rank), e_rank=int(r.e_rank), pc_rank=int(r.pc_rank), gl=float(r.gl),
                    ice=float(r.ice), lib_max=float(r.lib_max), src=str(r.src))
    print("rank_rows features for", len(feats), "molecules", round(time.time() - t0, 1), "s", flush=True)

    # ---- spectra + pairwise edges ----
    sp = pd.concat([pd.read_parquet(ROOT / f"work/msgpt/sim{k}_test.parquet") for k in range(3)],
                   ignore_index=True)
    sp["molecule_id"] = sp.molecule_id.astype(str)
    allowed = sorted({str(r["key"]) for r in rows})
    _init()
    spectra = _ST["ns"]["build_spectra"](sp, set(allowed))
    print("spectra", len(spectra), "/", len(allowed), round(time.time() - t0, 1), "s", flush=True)
    mids = sorted(set(spectra))
    tasks = [(mids[i], mids[j]) for i in range(len(mids)) for j in range(i + 1, len(mids))]
    _G["spectra"] = spectra
    edges = {}
    with Pool(a.workers, initializer=_init, initargs=(spectra,)) as P:
        for (aa, bb), best in P.imap_unordered(cos_pair, tasks, chunksize=256):
            if best is not None:
                edges.setdefault(aa, []).append((bb,) + best)
                edges.setdefault(bb, []).append((aa,) + best)
    print("edges (cos>=%.2f):" % COS_MIN, sum(len(v) for v in edges.values()),
          "molecules with >=1:", len(edges), round(time.time() - t0, 1), "s", flush=True)

    # ---- assemble per-molecule rows ----
    _init()
    out = []
    for r in rows:
        key = str(r["key"])
        smis = [str(x) for x in r["merged25"]]
        ids = [str(x) for x in r["ids25"]]
        truth_id, truth_rank = r.get("truth_id"), int(r.get("truth_rank", 0))
        tsmi = truth_smi.get(key)
        f1 = formula_of(smis[0]) if smis else None
        f2 = formula_of(smis[1]) if len(smis) > 1 else None
        ft = formula_of(tsmi) if tsmi else None
        gen = _ST["gen"]
        fp1 = gen.GetFingerprint(_ST["Chem"].MolFromSmiles(smis[0])) if smis else None
        fp2 = gen.GetFingerprint(_ST["Chem"].MolFromSmiles(smis[1])) if len(smis) > 1 else None
        fpt = gen.GetFingerprint(_ST["Chem"].MolFromSmiles(tsmi)) if tsmi else None
        from rdkit import DataStructs
        tan12 = float(DataStructs.TanimotoSimilarity(fp1, fp2)) if fp1 is not None and fp2 is not None else None
        tan1t = float(DataStructs.TanimotoSimilarity(fp1, fpt)) if fp1 is not None and fpt is not None else None
        ff = feats.get(key, {})
        # neighbour error stats at the deployed threshold (calibrators: all truth rows, identity-excluded)
        nbr = [(c, m, ad) for (b, c, m, ad) in edges.get(key, [])]
        e = [x for x in edges.get(key, []) if x[1] >= TAU_DEPLOYED]
        nbr_keys = [b for b, c, m, ad in e]
        nbr_rows = {str(x["key"]): x for x in rows}
        wrong = []
        for b in nbr_keys:
            o = nbr_rows.get(b)
            if o is None or not o.get("truth_id") or o.get("truth_id") == truth_id:
                continue
            w = int(o["truth_rank"]) != 1
            wrong.append(dict(key=b, cos=[x for x in e if x[0] == b][0][1], wrong=w,
                              truth_rank=int(o["truth_rank"]),
                              e1t=o.get("e1t"), tan1t=o.get("tan1t")))
        nw = sum(1 for x in wrong if x["wrong"])
        wcos = [x["cos"] ** 4 for x in wrong]
        out.append(dict(key=key, status=r.get("status", "ok"), n_new=int(r["n_new"]),
                        n_anchor=int(r["n_anchor"]), top1_cos=float(r.get("top1_cos", 0.0)),
                        smiles25=smis, ids25=ids, kinds=list(r["kinds"]),
                        truth_id=truth_id, truth_rank=truth_rank, truth_smi=tsmi,
                        f1=f1, f2=f2, ft=ft,
                        e12=delta_str(f1, f2), e1t=delta_str(f1, ft),
                        tan12=tan12, tan1t=tan1t,
                        feats1=ff.get(smis[0]) if smis else None,
                        feats2=ff.get(smis[1]) if len(smis) > 1 else None,
                        edge_n=len(e), edge_cos_max=max([x[1] for x in e], default=0.0),
                        edges=[(b, round(c, 4)) for b, c, m, ad in e],
                        nbr_wrong=nw, nbr_n=len(wrong),
                        nbr_err=round(nw / len(wrong), 4) if wrong else None,
                        nbr_err_w=round(sum(c for c, x in zip(wcos, wrong) if x["wrong"]) / sum(wcos), 4)
                        if wrong and sum(wcos) > 0 else None,
                        nbr_truth23=sum(1 for x in wrong if x["wrong"] and 2 <= x["truth_rank"] <= 3),
                        nbr_e1t=Counter(x["e1t"] for x in wrong if x["wrong"]).most_common(3),
                        nbr_tan1t_mean=round(float(np.mean([x["tan1t"] for x in wrong if x["wrong"]
                                                            and x["tan1t"] is not None])), 4)
                        if any(x["wrong"] and x["tan1t"] is not None for x in wrong) else None))
    print("assembled", len(out), "rows", round(time.time() - t0, 1), "s", flush=True)
    (W / a.out).write_text(json.dumps(dict(rows=out, tau_deployed=TAU_DEPLOYED, cos_min=COS_MIN),
                                      indent=1), encoding="utf-8")
    ok = [x for x in out if x["status"] == "ok"]
    print("rule population (status ok):", len(ok),
          "with >=1 deployed-edge neighbour:", sum(1 for x in ok if x["edge_n"] >= 1))
    print("r1 correct overall:", sum(1 for x in ok if x["truth_rank"] == 1), "/", len(ok))
    print("saved", W / a.out, "wall", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()

"""Leak-free-molecule replay of unlocked APRIOR (cell 33).

Quoted notebook code:
  score_i = -gamma * ln(i + 1) + lam * ll_i
  order = sorted(range(len(candidates)), key=lambda i: (-score[i], i))
  if keep1:
      order = [0] + [i for i in order if i != 0]
The sweep uses keep1=False. ap_train is copied from cell 33 lines 115-182, with one
explicit leakage guard: all sanpier-validation truth keys are removed BEFORE the seed-0
sample of 60,000 enveda-180 training structures. APRIOR_PROTECT uses library_max only;
these panels have no submission_pre_apex_extlib.csv and therefore no ExtLib-promotion
shield to reconstruct (protected_apex = 0, exactly as for an absent snapshot).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

from r1prec_common import (
    cohort, observed_adducts, panel, simulation_queries, summarize_thresholds, validation_keys,
)

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = ROOT / "analysis/deepseek"
AP_TA = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-")
AP_OBS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+")
AP_SMARTS = {
    "cooh": "[CX3](=O)[OX2H1]", "phenol": "c[OX2H1]", "sulfo": "S(=O)(=O)[OH]", "phos": "P(=O)[OH]",
    "amine_basic": "[NX3;H2,H1,H0;!$(NC=O);!$(N-a);!$(N-S(=O)=O);!$(N-C=N)]", "aniline": "[NX3;H2,H1;$(N-a)]",
    "pyridine": "[nX2]", "amide": "C(=O)[NX3]", "imidazole": "c1ncc[nH]1", "guan": "NC(=N)N",
    "ester": "[CX3](=O)[OX2][#6]", "lactone": "[C;R](=O)[O;R]", "glyco": "[OX2H][CX4][CX4][OX2H]", "enol": "[OX2H]C=C",
    "oh_any": "[OX2H]", "nh_any": "[#7;!H0]", "quat": "[N+;!$(N=O);!$(N-[O-])]", "nitro": "[N+](=O)[O-]", "thiol": "[SX2H]",
    "carbonyl": "[CX3]=O", "halogen": "[Cl,Br,I]",
    "acid_any": "[$([CX3](=O)[OX2H1]),$(S(=O)(=O)[OH]),$(P(=O)[OH]),$(c[OX2H1])]",
}
AP_CLIP = 1e-3
GAMMA = 1.5
LAMS = [0.25, 0.35, 0.50, 0.65, 0.75, 1.00]
LIB_TAUS = [0.80, 0.85, 0.90, 0.95, 1.01]
RDLogger.DisableLog("rdApp.*")


def ap_featurizer():
    pats = [Chem.MolFromSmarts(v) for v in AP_SMARTS.values()]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

    def feats(smi):
        try:
            mol = Chem.MolFromSmiles(smi)
        except Exception:
            mol = None
        if mol is None:
            return None
        fp = np.asarray(gen.GetCountFingerprintAsNumPy(mol), dtype=np.float32)
        sm = np.array([len(mol.GetSubstructMatches(p)) for p in pats], np.float32)
        d = np.array([
            Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
            rdMolDescriptors.CalcNumHBD(mol), rdMolDescriptors.CalcNumHBA(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol), mol.GetNumHeavyAtoms(),
            sum(a.GetSymbol() == "N" for a in mol.GetAtoms()),
            sum(a.GetSymbol() == "O" for a in mol.GetAtoms()),
            sum(a.GetSymbol() == "S" for a in mol.GetAtoms()),
            Chem.GetFormalCharge(mol),
        ], np.float32)
        return np.concatenate([fp, sm, d])

    return feats


def ap_train(train_path, validation, n_train=60_000, trees=300, seed=0):
    """Cell 33 ap_train plus exclusion of validation structures before sampling."""
    import lightgbm as lgb

    t0 = time.monotonic()
    tbl = pq.read_table(train_path, columns=["ingest_lib", "inchikey14", "normalized_smiles", "adduct"])
    tbl = tbl.filter(pc.equal(tbl["ingest_lib"], "enveda-180"))
    tbl = tbl.filter(pc.is_in(tbl["adduct"], value_set=pa.array(list(AP_TA))))
    df = tbl.select(["inchikey14", "adduct"]).to_pandas().drop_duplicates()
    df = df[~df.inchikey14.isin(validation)]
    keys = np.array(sorted(df.inchikey14.unique()))
    rng = np.random.default_rng(seed)
    keys = keys[rng.permutation(len(keys))[:n_train]]
    chosen = set(keys)
    df = df[df.inchikey14.isin(chosen)]
    has = {a: set(df.loc[df.adduct == a, "inchikey14"]) for a in AP_OBS}
    sm = tbl.select(["inchikey14", "normalized_smiles"]).to_pandas()
    sm = sm[sm.inchikey14.isin(chosen)].drop_duplicates("inchikey14")
    smi = dict(zip(sm.inchikey14, sm.normalized_smiles))
    feats = ap_featurizer()
    X, Y = [], []
    for k in keys:
        f = feats(smi[k])
        if f is None:
            continue
        X.append(f)
        Y.append([k in has[a] for a in AP_OBS])
    X, Y = np.stack(X), np.asarray(Y, np.float32)
    models = []
    for j in range(len(AP_OBS)):
        models.append(lgb.LGBMClassifier(
            n_estimators=trees, learning_rate=0.05, num_leaves=63, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, random_state=seed, n_jobs=4,
            verbose=-1,
        ).fit(X, Y[:, j]))
    info = dict(
        train_molecules=int(len(X)), label_rates=[round(float(v), 4) for v in Y.mean(0)],
        engine="lightgbm", train_s=round(time.monotonic() - t0, 1),
        validation_excluded_before_sampling=len(validation), trees=trees, seed=seed,
    )
    print("APRIOR trained", info, flush=True)
    return models, info


def ap_loglik(models, feats, smiles_list, observed, cache):
    """Cell 33 ap_loglik with the same global-per-run SMILES feature cache as ap_run."""
    rows, ok = [], []
    for smi in smiles_list:
        if smi not in cache:
            cache[smi] = feats(smi)
        f = cache[smi]
        ok.append(f is not None)
        rows.append(f if f is not None else None)
    if not any(ok):
        return [None] * len(smiles_list)
    dim = len(next(r for r in rows if r is not None))
    X = np.stack([r if r is not None else np.zeros(dim, np.float32) for r in rows])
    P = np.clip(np.stack([m.predict_proba(X)[:, 1] for m in models], 1), AP_CLIP, 1 - AP_CLIP)
    y = np.array([float(observed[a]) for a in AP_OBS], np.float32)
    ll = (y * np.log(P) + (1 - y) * np.log(1 - P)).sum(1)
    return [float(v) if o else None for v, o in zip(ll, ok)]


def ap_rerank(candidates, ll, lam, gamma=GAMMA, keep1=False):
    """Cell 33 ap_rerank verbatim, including upper-median imputation for unscored candidates."""
    known = sorted(v for v in ll if v is not None)
    if not known:
        return list(candidates)
    med = known[len(known) // 2]
    score = [-gamma * math.log(i + 1) + lam * (v if v is not None else med) for i, v in enumerate(ll)]
    order = sorted(range(len(candidates)), key=lambda i: (-score[i], i))
    if keep1:
        order = [0] + [i for i in order if i != 0]
    return [candidates[i] for i in order]


def main() -> None:
    validation = validation_keys()
    query = simulation_queries(validation)
    seen = observed_adducts(query)
    models, model_info = ap_train(ROOT / "data/train.parquet", validation)
    feats = ap_featurizer()
    items = panel(validation, set(seen))
    print("validation structures", len(validation), "query molecules", len(seen), "deduplicated lists", len(items), flush=True)

    run_rows, fire_rows = [], []
    for item in items:
        query_ik = item["query_ik"]
        if not seen[query_ik] & set(AP_TA):
            continue
        observed = {a: a in seen[query_ik] for a in AP_OBS}
        candidates, truths = item["smiles"], item["truths"]
        ll = ap_loglik(models, feats, candidates, observed, {})
        for lam in LAMS:
            _evaluate(run_rows, fire_rows, item, candidates, truths, ll, "lam", lam, 0.90)
        for lib_tau in LIB_TAUS:
            _evaluate(run_rows, fire_rows, item, candidates, truths, ll, "protect_lib", 0.50, lib_tau)
        print(item["run"], item["mid"], "candidates", len(candidates), flush=True)

    runs = pd.DataFrame(run_rows)
    fires = pd.DataFrame(fire_rows)
    runs.to_csv(OUT / "r1prec_aprior_thresholds.csv", index=False)
    fires.to_csv(OUT / "r1prec_aprior_fires.csv", index=False)
    summary = summarize_thresholds(runs, "lam")
    summary["model"] = model_info
    summary["coverage"] = {
        "validation_structures": len(validation),
        "query_molecules": len(seen),
        "deduplicated_lists": len(items),
        "fair_lists": sum("fair" in item["run"] for item in items),
        "fair_class2_lists": sum("fair" in item["run"] and not item["cls1"] for item in items),
        "protected_apex": 0,
        "note": "One list per truth key (v69-fair > v66 > v65 > v62), not repeated pipeline versions.",
    }
    (OUT / "r1prec_aprior_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def _evaluate(run_rows, fire_rows, item, candidates, truths, ll, sweep, lam, lib_tau):
    protected = item["lib_max"] >= lib_tau
    output = list(candidates) if protected else ap_rerank(candidates, ll, lam=lam, keep1=False)
    old_smiles, new_smiles = candidates[0], output[0]
    fired = new_smiles != old_smiles
    old_correct = bool(truths[0])
    new_correct = bool(truths[candidates.index(new_smiles)])
    run_rows.append(dict(
        run=item["run"], mid=item["mid"], key=item["key"], sweep=sweep, threshold=lam, value=lib_tau,
        fired=fired, old_correct=old_correct, new_correct=new_correct,
        fix=fired and not old_correct and new_correct,
        break_=fired and old_correct and not new_correct,
        lib_max=item["lib_max"], protected=protected,
        fair=bool("fair" in item["run"]), cls1=item["cls1"], cohort=cohort(item),
    ))
    if fired:
        fire_rows.append(dict(run=item["run"], mid=item["mid"], key=item["key"], sweep=sweep,
                              threshold=lam, value=lib_tau, old_smiles=old_smiles, new_smiles=new_smiles,
                              old_correct=old_correct, new_correct=new_correct,
                              lib_max=item["lib_max"], cls1=item["cls1"]))


if __name__ == "__main__":
    main()

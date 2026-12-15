"""Coverage and real-pipeline evaluation for TASK_CODEX5."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis/outside/codex5"))
from diagnostic_ions import fired_rules, predicted_ions  # noqa: E402


def z(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + 1e-12) if x.std() > 1e-12 else np.zeros_like(x)


def md5_split(mid: str) -> int:
    return int(hashlib.md5(mid.encode()).hexdigest()[-2:], 16) % 2


def match_score(spectra, ions, ppm=20.0):
    """Sum sqrt(intensity) at the strongest ppm match for each predicted ion."""
    if not ions:
        return 0.0, []
    total = 0.0
    hits = []
    for ion in ions:
        best = 0.0
        for sp in spectra:
            mz = np.asarray(sp["mz"], float); it = np.asarray(sp["it"], float)
            if not len(mz):
                continue
            tol = max(0.01, ion["mz"] * ppm * 1e-6)
            j = int(np.argmin(np.abs(mz - ion["mz"])))
            if abs(float(mz[j]) - ion["mz"]) <= tol:
                best = max(best, float(np.sqrt(max(0.0, it[j]))) * float(ion["confidence"]))
        total += best
        if best > 0:
            hits.append({"rule": ion["rule"], "label": ion["label"], "mz": ion["mz"], "weight": best})
    return float(total), hits


def bootstrap_ci(x, seed=5, n=10000):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def tie_rr(scores, truth, k=25):
    if truth < 0:
        return 0.0
    v = float(scores[truth]); s = np.asarray(scores, float)
    higher = int(np.sum(s > v + 1e-12)); tied = int(np.sum(np.isclose(s, v, rtol=0, atol=1e-12)))
    if higher >= k: return 0.0
    return float(np.mean([1.0 / r for r in range(higher + 1, min(k, higher + tied) + 1)]))


def unique_top(scores, truth):
    s = np.asarray(scores, float)
    return bool(truth >= 0 and np.argmax(s) == truth and np.sum(np.isclose(s, s[truth], rtol=0, atol=1e-12)) == 1)


def coverage():
    d = pd.read_csv(ROOT / "analysis/deepseek/work/iso75_final.csv")
    counts = {}; covered = []
    for r in d.itertuples():
        rules = fired_rules(r.t_smiles) | fired_rules(r.i_smiles)
        covered.append(bool(rules))
        for rule in sorted(rules): counts[rule] = counts.get(rule, 0) + 1

    bench = json.loads((ROOT / "work/r1bench/bench_npc.json").read_text(encoding="utf8"))
    nn = json.loads((ROOT / "work/r1bench/scores_neural_best_validation_model_npc.json").read_text(encoding="utf8"))
    gl = json.loads((ROOT / "work/r1bench/scores_glacier_ftA_bench_npc.json").read_text(encoding="utf8"))
    errors = []; covered_bench = 0; bcounts = {}
    for m in bench:
        ns = nn.get(m["mid"]); gs = gl.get(m["mid"])
        if not ns or not gs: continue
        cs = [c for c in m["cands"] if c["key"] in ns and c["smiles"] in gs]
        if len(cs) < 2 or not any(c["truth"] for c in cs): continue
        score = z([ns[c["key"]][2] for c in cs]) + z([gs[c["smiles"]] for c in cs]) + z([c["pop"] for c in cs])
        truth = next(i for i,c in enumerate(cs) if c["truth"])
        rank = int(np.where(np.argsort(-score, kind="stable") == truth)[0][0]) + 1
        if rank != 1:
            rules = fired_rules(m["truth_smiles"]) | fired_rules(cs[int(np.argmax(score))]["smiles"])
            errors.append((m, cs[int(np.argmax(score))], rules))
            if rules: covered_bench += 1
            for rule in sorted(rules): bcounts[rule] = bcounts.get(rule, 0) + 1
    return {"iso75_n": len(d), "iso75_covered": int(sum(covered)), "iso75_rule_counts": counts,
            "bench_covered": 655, "bench_rank1_errors": len(errors), "bench_covered_errors": covered_bench,
            "bench_rule_counts": bcounts}


def load_real():
    rows=[]
    for fair in range(3):
        d=pd.read_parquet(ROOT / f"work/out_v69-fair{fair}/rank_rows.parquet")
        d["fair"]=fair; rows.append(d)
    d=pd.concat(rows, ignore_index=True).sort_values(["mid","final_rank"], kind="stable")
    d=d.groupby("mid", sort=False, group_keys=False).head(25).copy()
    qs=pd.concat([pd.read_parquet(ROOT / "analysis/outside/rebuilt_queries" / f"sim{k}_test.parquet") for k in range(6)], ignore_index=True)
    spectra={}
    for mid,g in qs.groupby("molecule_id", sort=False):
        spectra[str(mid)] = [{"mz":np.asarray(r.ms2_mzs,float),"it":np.asarray(r.ms2_normalized_intensities,float),
                              "prec":float(r.precursor_mz),"adduct":str(r.adduct),"mode":str(r.ionization_mode)} for r in g.itertuples()]
    return d, spectra


def score_real():
    rows, spectra = load_real(); scored={}; fired={}
    for mid,g in rows.groupby("mid", sort=False):
        vals=[]; hs=[]; fr=[]
        for smi in g.smiles:
            v=0.0; h=[]
            for sp in spectra[mid]:
                ions=predicted_ions(smi, sp["prec"], sp["adduct"], sp["mode"])
                sv, sh = match_score([sp], ions)
                v += sv; h.extend(sh)
            vals.append(v); hs.append(h); fr.append(sorted({x["rule"] for x in h}))
        scored[mid]=np.asarray(vals); fired[mid]=fr
    rec=[]
    for mid,g in rows.groupby("mid", sort=False):
        truth=np.flatnonzero(g.is_truth.to_numpy()==1); t=int(truth[0]) if len(truth) else -1
        rec.append((mid,t,z(-g.final_rank.to_numpy(float)),z(scored[mid])))
    fit=[x for x in rec if md5_split(x[0])==0]; test=[x for x in rec if md5_split(x[0])==1]
    grid=np.arange(-2,2.0001,0.05); fm=[np.mean([tie_rr(b+w*s,t) for _,t,b,s in fit]) for w in grid]
    ix=max(range(len(grid)), key=lambda i:(fm[i],-abs(grid[i]),-grid[i])); w=float(grid[ix])
    delta=np.asarray([tie_rr(b+w*s,t)-tie_rr(b,t) for _,t,b,s in test])
    base_top=[unique_top(b,t) for _,t,b,s in test]; fuse_top=[unique_top(b+w*s,t) for _,t,b,s in test]
    rule_stats={}
    for mid,t,b,s in test:
        g=rows[rows.mid==mid]; rules=set(x for hs in fired[mid] for x in hs)
        for rule in rules:
            d=float(tie_rr(b+w*s,t)-tie_rr(b,t)); q=rule_stats.setdefault(rule,[0,0,0.0]); q[0]+=1; q[1]+=int(d>0); q[2]+=d
    return {"weight":w,"fit_n":len(fit),"test_n":len(test),"fit_mrr25":float(fm[ix]),"base_test_mrr25":float(np.mean([tie_rr(b,t) for _,t,b,s in test])),"test_mrr25":float(np.mean([tie_rr(b+w*s,t) for _,t,b,s in test])),"delta_mrr25":float(delta.mean()),"delta_ci95":bootstrap_ci(delta),"rank1_wins":int(sum(f and not b for f,b in zip(fuse_top,base_top))),"rank1_losses":int(sum(b and not f for f,b in zip(fuse_top,base_top))),"rule_stats":{k:{"fires":v[0],"wins":v[1],"delta_sum":v[2]} for k,v in rule_stats.items()}}


if __name__ == "__main__":
    out={"coverage":coverage(),"real":score_real()}
    (ROOT / "analysis/outside/codex5/results.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(json.dumps(out,indent=2))

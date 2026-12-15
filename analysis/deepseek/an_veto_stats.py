"""AN-VETO: feature distributions + candidate/truth joint counts before any gate is chosen."""
import json
from pathlib import Path

import numpy as np

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")


def load(name):
    d = json.loads((W / name).read_text(encoding="utf-8"))
    return d["rows"]


def is_truth_a(r, c):
    return str(c["key"]) == str(r["key"])


def is_truth_b(r, c):
    return str(c["metric"]) == str(r["truth_id"])


def summarize(name, truth_fn):
    rows = [r for r in load(name) if r.get("cands")]
    print(f"\n=== {name}: {len(rows)} rows with a candidate ===")
    n = len(rows)
    base1 = np.array([r["truth_rank_base"] == 1 for r in rows])
    c1 = np.array([truth_fn(r, r["cands"][0]) for r in rows])
    anyc = np.array([any(truth_fn(r, c) for c in r["cands"]) for r in rows])
    top5 = np.array([any(truth_fn(r, c) for c in r["cands"][:5]) for r in rows])
    print(f"base1 truth {base1.mean():.3f}  cand1 truth {c1.mean():.3f}  truth in cands {anyc.mean():.3f}"
          f"  truth in top5 cands {top5.mean():.3f}")
    print(f"cand1 truth & base1 truth: {int((c1 & base1).sum())}   cand1 truth & base1 wrong:"
          f" {int((c1 & ~base1).sum())}   base1 truth & cand1 not truth: {int((base1 & ~c1).sum())}")
    # score margins
    rows2 = []
    for r in rows:
        b = [x for x in r["base_score"] if x is not None and np.isfinite(x)]
        if b:
            mu, sd = float(np.mean(b)), float(np.std(b))
        else:
            mu, sd = 0.0, 1.0
        for j, c in enumerate(r["cands"]):
            rows2.append(dict(j=j, score=c["score"], base1=r["base_score"][0] if r["base_score"] else None,
                              bmax=max(b) if b else None, mu=mu, sd=sd, a_mc=c["a_mc"],
                              a_tan=c["a_tan"], tan_top1=c["tan_top1"], top1_mc=r["top1_mc"],
                              n_anchor=r["n_anchor"], truth=truth_fn(r, c),
                              base1_truth=r["truth_rank_base"] == 1))
    for key in ("a_mc", "a_tan", "tan_top1", "top1_mc"):
        v = np.array([x[key] for x in rows2], float)
        q = np.quantile(v, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
        print(f"{key}: quantiles {np.round(q, 3).tolist()}")
    m = np.array([x["score"] - x["base1"] if x["base1"] is not None else np.nan for x in rows2], float)
    z = np.array([(x["score"] - x["mu"]) / (x["sd"] + 1e-9) for x in rows2], float)
    print("margin(cand-base1):", np.round(np.nanquantile(m, [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]), 3).tolist())
    print("z(cand in base distribution):", np.round(np.quantile(z, [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]), 3).tolist())
    tv = np.array([x["truth"] for x in rows2], bool)
    print(f"candidate entries {len(rows2)}, truth entries {int(tv.sum())}")
    for key in ("a_mc", "a_tan", "tan_top1", "top1_mc"):
        v = np.array([x[key] for x in rows2], float)
        print(f"  truth rows {key} mean {v[tv].mean():.3f} vs non-truth {v[~tv].mean():.3f}")


summarize("an_veto_b_warm.json", is_truth_b)
summarize("an_veto_a_warm.json", is_truth_a)
summarize("an_veto_a_cold.json", is_truth_a)

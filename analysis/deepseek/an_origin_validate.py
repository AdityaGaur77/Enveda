"""Consistency checks for the final AN-ORIGIN artifacts."""
from pathlib import Path
import json
import math

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "work/an_origin"
R = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
B = json.loads((OUT / "bench.json").read_text(encoding="utf-8"))
rows = B["rows"]
checks = {}
assert len(rows) == R["n_tasks"] == 100
assert all(not r.get("error") for r in rows)
checks["100_complete_queries"] = True

# The requested sensitivity is exact: no residual reference at >=0.95 after own-key removal.
assert sum(r["reference_audit"]["near_095_removed"] for r in rows) == 0
assert sum(r["reference_audit"]["own_key_indices"] for r in rows) == 100
assert sum(r["reference_audit"]["unit_tanimoto_references"] for r in rows) == 100
rank_pairs = []
for r in rows:
    for key in r:
        if key.startswith("rank_") and key.endswith("_cut"):
            uncut = key[:-3] + "uncut"
            if uncut in r:
                assert r[key] == r[uncut], (r["key"], key, r[key], r[uncut])
                rank_pairs.append((r["key"], key))
checks["cut_uncut_rank_pairs_identical"] = len(rank_pairs)

# Every reported paired point estimate must equal the corresponding observed MRR difference.
wb = R["combined"]["warm"]["baseline"]
for name, a in R["pure"].items():
    assert math.isclose(a["delta_vs_shipped"]["mean"], a["all"]["mrr25"] - wb["pure"]["mrr25"], abs_tol=1e-12)
for scenario, block in R["combined"].items():
    base = block["baseline"]
    for name, a in block["arms"].items():
        assert math.isclose(a["delta_exact"]["mean"], a["exact"]["mrr25"] - base["exact"]["mrr25"], abs_tol=1e-12)
        assert math.isclose(a["delta_pure"]["mean"], a["pure"]["mrr25"] - base["pure"]["mrr25"], abs_tol=1e-12)
        assert math.isclose(a["delta_slot"]["mean"], a["slot"]["mrr25"] - base["slot"]["mrr25"], abs_tol=1e-12)
        for d in (a["delta_exact"], a["delta_pure"], a["delta_slot"]):
            assert d["lo95"] <= d["hi95"]
            assert d["improved"] + d["harmed"] + d["unchanged"] == 100
checks["paired_point_estimates_and_ci_shapes"] = True

model_all = R["baseline_reconciliation"]["observed_model_mrr25"]
model_inbase = model_all * 10.0
for name, a in R["reverse"].items():
    assert math.isclose(a["delta_all"]["mean"], a["all"]["mrr25"] - model_all, abs_tol=1e-12)
    assert math.isclose(a["delta_inbase"]["mean"], a["inbase"]["mrr25"] - model_inbase, abs_tol=1e-12)
    assert a["delta_all"]["improved"] + a["delta_all"]["harmed"] + a["delta_all"]["unchanged"] == 100
    assert a["delta_inbase"]["improved"] + a["delta_inbase"]["harmed"] + a["delta_inbase"]["unchanged"] == 10
checks["reverse_ci_suffix_regression"] = True

rec = R["baseline_reconciliation"]
for a, b in (("expected_warm_pure_legacy_mrr5", "observed_warm_pure_legacy_mrr5"),
             ("expected_warm_exact_legacy_mrr5", "observed_warm_exact_legacy_mrr5"),
             ("expected_model_mrr25", "observed_model_mrr25")):
    assert math.isclose(rec[a], rec[b], abs_tol=1e-12)
checks["frozen_baseline_reconciliation"] = True

# Decision gate: every warm intervention has a negative point estimate; none qualifies.
for scenario in ("warm", "cold"):
    for a in R["combined"][scenario]["arms"].values():
        assert a["delta_exact"]["mean"] < 0
checks["all_16_warm_and_cold_interventions_negative"] = True
report = (HERE / "an_origin.md").read_text(encoding="utf-8")
assert report.splitlines()[2] == "## Defaults rejected"
assert "**Verdict: NO-GO.**" in report
assert "0.21699" in report and "-0.01200" in report
checks["report_verdict_and_best_arm"] = True

payload = dict(status="PASS", checks=checks,
               warm_baseline_mrr25=wb["exact"]["mrr25"],
               best_warm_delta=max((a["delta_exact"]["mean"] for a in R["combined"]["warm"]["arms"].values())),
               best_warm_delta_ci=R["combined"]["warm"]["arms"]["warm_product_density_cut"]["delta_exact"],
               runtime_secs=B["wall_secs"])
(OUT / "validation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps(payload, indent=2))

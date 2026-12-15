"""Mechanism checks from an_key_evidence.json: within-group spread and raw-row sensitivity."""
import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "an_key_evidence.json").read_text(encoding="utf-8"))


def rr(r):
    return 1.0 / r if r and 1 <= r <= 25 else 0.0


out = {}
for scen in ("warm", "cold"):
    for power in ("1", "4"):
        spreads = []
        n_multi_truth = 0
        n_identical_truth = 0
        raw_delta = {"sum": [], "lse": []}
        n_raw = 0
        for row in d["rows"]:
            p = row.get("scenarios", {}).get(scen, {}).get("powers", {}).get(power)
            if not p or not p.get("eligible"):
                continue
            if p["truth_group_size"] > 1:
                n_multi_truth += 1
                vs = p["truth_variant_scores"]
                spread = max(vs) - min(vs)
                spreads.append(spread)
                n_identical_truth += spread == 0
            if p.get("raw_row_sensitivity"):
                n_raw += 1
                for arm in ("sum", "lse"):
                    raw_delta[arm].append(
                        rr(p["raw_row_sensitivity"][arm]) - rr(p["ranks"][arm]))
        spreads.sort()
        out[f"{scen}_pow{power}"] = dict(
            n_multi_truth_group=n_multi_truth,
            n_truth_group_all_scores_identical=n_identical_truth,
            truth_group_spread_p50=(spreads[len(spreads) // 2] if spreads else None),
            truth_group_spread_p90=(spreads[int(len(spreads) * 0.9)] if spreads else None),
            truth_group_spread_max=(spreads[-1] if spreads else None),
            molecules_with_exact_duplicate_rows=n_raw,
            raw_row_sum_delta_mrr=(sum(raw_delta["sum"]) / len(raw_delta["sum"])
                                   if raw_delta["sum"] else None),
            raw_row_lse_delta_mrr=(sum(raw_delta["lse"]) / len(raw_delta["lse"])
                                   if raw_delta["lse"] else None),
        )
print(json.dumps(out, indent=1))
(W / "an_key_mechanism.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

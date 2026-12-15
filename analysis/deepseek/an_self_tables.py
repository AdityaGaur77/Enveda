"""Dump the full AN-SELF arm tables from the saved stage2 JSONs (no parquet, no RDKit)."""
import json
from pathlib import Path

S = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\an_self")

for tag, label in (("", "WARM  neighbours = analog_var_neighbors_2ad.parquet"),
                   ("_cold", "COLD  neighbours = an_cold_enveda_neighbors.parquet")):
    b = json.loads((S / f"stage2{tag}.json").read_text())
    print("=" * 100)
    print(label)
    print("base rank_model: mrr25 %.5f  mrr5 %.5f" % (b["base"]["mrr25"], b["base"]["mrr5"]))
    print("%-16s %8s %8s %8s %6s %6s %6s" % ("arm", "mrr25", "mrr5", "bench5", "top1", "top5", "found"))
    for name, d in sorted(b["diag"].items(), key=lambda kv: -kv[1]["mrr25"]):
        print("%-16s %8.5f %8.5f %8.5f %6.3f %6.3f %6d" % (
            name, d["mrr25"], d["mrr5"], d["bench_mrr5"], d["top1"], d["top5"], d["found"]))
    print("\npaired deltas within aggregation")
    for k, v in b["pairs"].items():
        print("  %-30s d25 %+.5f [%+.5f,%+.5f]  d5 %+.5f [%+.5f,%+.5f]" % (
            k, v["mrr25"]["mean"], v["mrr25"]["lo95"], v["mrr25"]["hi95"],
            v["mrr5"]["mean"], v["mrr5"]["lo95"], v["mrr5"]["hi95"]))
    print("\nusage")
    for k, v in b["usage"].items():
        if v["pairs"]:
            print("  %-8s targets %2d pairs %3d wrong %3d cos_med %.3f tan_med %.3f tans>=0.4 %d/%d"
                  % (k, v["targets_with_pseudo"], v["pairs"], v["wrong"],
                     sorted(v["cos"])[len(v["cos"]) // 2],
                     sorted(v["tans"])[len(v["tans"]) // 2] if v["tans"] else float("nan"),
                     sum(1 for t in v["tans"] if t >= 0.4), len(v["tans"])))
    print("gates", b["gthr"], {k: len(v) for k, v in b["gates"].items()})

"""Print the exact numbers quoted in an_full.md, in headline units, so the prose can be checked."""
import json
from pathlib import Path

W = Path("analysis/deepseek/work")
Q = 0.4 * 796 / 897

ARMS = ["rep_full1", "ins_full1", "ins_1_pool250", "ins_1_pool25", "within1_after_pin1",
        "shipped_cos1", "within1_after", "shipped_cos4", "within1_after_pin2",
        "within1_after_pin1_m", "within1_after_pin3", "within1_after_pin2_m",
        "ins_pop1", "within1_after_pin1_m0", "within1", "ins_next5", "rank_model",
        "insfull_reorder_pin1"]

for name in ("an_full_warm3.json", "an_full_cold3.json", "an_full_warm_fit.json"):
    d = json.loads((W / name).read_text())
    print("=" * 92)
    print(name)
    print("%-24s %7s %7s %8s %9s | %9s %9s" % ("arm", "mrr5", "MRR25", "dMRR25", "dheadline", "lo", "hi"))
    for a in ARMS:
        s = d["summary"].get(a)
        b = d["boot"].get(a, {}).get("vs_base")
        if not s or not b:
            continue
        print("%-24s %7.5f %7.5f %+8.5f %+9.5f | %+9.5f %+9.5f"
              % (a, s["mrr5"], s["mrr25"], b["mrr25"]["mean"], Q * b["mrr5"]["mean"],
                 Q * b["mrr5"]["lo95"], Q * b["mrr5"]["hi95"]))

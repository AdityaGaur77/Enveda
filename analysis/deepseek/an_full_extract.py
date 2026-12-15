"""Extract the arms I will quote in the report, with exact numbers."""
import json
import sys
from pathlib import Path

W = Path("analysis/deepseek/work")
ARMS = ["rank_model", "shipped_cos4", "shipped_cos1", "ins_full1", "ins_full1l075", "ins_full4",
        "ins_1_pool25", "ins_1_pool50", "ins_1_pool100", "ins_1_pool250", "ins_next5", "ins_pop1",
        "rep_full1", "within1", "within1_after", "within1_after_pin1", "within1_after_pin2", "within1_after_pin3",
        "within1_after_pin1_m", "within1_after_pin1_m0", "within1_after_pin2_m", "within1_after_pin2_m0",
        "insfull_reorder_pin1"]

for name in sys.argv[1:]:
    d = json.loads((W / name).read_text())
    print("=" * 100)
    print(name, "tasks", d["n_tasks"], "wall", round(d["wall_secs"]), "t_fp %.2f t_model %.2f rows %.0f"
          % (d["t_fp_mean"], d["t_model_mean"], d["n_rows_mean"]))
    print("%-22s %5s %5s %5s %8s %9s %8s | %8s [%8s,%8s]  %8s [%8s,%8s]"
          % ("arm", "t1", "t5", "t25", "mrr5", "gain", "mrr25", "dMRR25", "lo", "hi", "dmrr5", "lo", "hi"))
    for a in ARMS:
        s = d["summary"].get(a)
        if not s:
            continue
        b = d["boot"].get(a, {}).get("vs_base")
        if b:
            v, v5 = b["mrr25"], b["mrr5"]
            print("%-22s %5.2f %5.2f %5.2f %8.5f %+9.5f %8.5f | %+8.5f [%+8.5f,%+8.5f]  %+8.5f [%+8.5f,%+8.5f]"
                  % (a, s["top1"], s["top5"], s["top25"], s["mrr5"], s["gain"], s["mrr25"],
                     v["mean"], v["lo95"], v["hi95"], v5["mean"], v5["lo95"], v5["hi95"]))
        else:
            print("%-22s %5.2f %5.2f %5.2f %8.5f %+9.5f %8.5f |"
                  % (a, s["top1"], s["top5"], s["top25"], s["mrr5"], s["gain"], s["mrr25"]))

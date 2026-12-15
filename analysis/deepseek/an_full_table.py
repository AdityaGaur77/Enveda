"""Print an an_full_bench JSON as a table."""
import json
import sys
from pathlib import Path

p = Path(sys.argv[1])
if not p.is_absolute():
    p = Path("analysis/deepseek/work") / p
d = json.loads(p.read_text())
print("nb", d["nb"], "tasks", d["n_tasks"], "wall", round(d["wall_secs"], 1), "workers", d["workers"])
print("t_fp mean %.2f  t_model mean %.2f  median %.2f  rows mean %.0f"
      % (d["t_fp_mean"], d["t_model_mean"], d["t_model_median"], d["n_rows_mean"]))
base = d["base"]
print("\n%-28s %5s %5s %6s %6s %8s %8s %8s %8s" % ("arm", "top1", "top5", "top25", "mrr5", "gain", "mrr25", "dM25", "ci"))
for c, s in sorted(d["summary"].items(), key=lambda kv: -kv[1]["mrr5"]):
    b = d["boot"].get(c)
    if b:
        v = b["vs_model"]["mrr25"]
        print("%-28s %5.2f %5.2f %6.2f %6.3f %+8.5f %8.5f %+8.5f  [%+.5f,%+.5f]"
              % (c, s["top1"], s["top5"], s["top25"], s["mrr5"], s["gain"], s["mrr25"], v["mean"], v["lo95"], v["hi95"]))
    else:
        print("%-28s %5.2f %5.2f %6.2f %6.4f %+8.5f %8.5f" % (c, s["top1"], s["top5"], s["top25"], s["mrr5"], s["gain"], s["mrr25"]))
print("\nvs %s: mrr5 delta and mrr25 delta" % base)
for c in sorted(d["boot"], key=lambda k: -d["summary"][k]["mrr5"]):
    v5 = d["boot"][c]["vs_base"]["mrr5"]
    v25 = d["boot"][c]["vs_base"]["mrr25"]
    print("  %-28s mrr5 %+0.5f [%+0.5f,%+0.5f]   mrr25 %+0.5f [%+0.5f,%+0.5f]"
          % (c, v5["mean"], v5["lo95"], v5["hi95"], v25["mean"], v25["lo95"], v25["hi95"]))

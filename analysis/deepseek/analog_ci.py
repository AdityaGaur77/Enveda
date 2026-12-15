import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for name in ("analog_deployed_w1.json", "analog_deployed_w4.json"):
    d = json.loads((W / name).read_text())
    print("=" * 15, name, "pow", d["pow"], "tasks", d["n_tasks"], "wall", round(d["wall_secs"], 1))
    for k in ("rank_amax_k5", "rank_m5_amax_k5", "rank_amax_k1", "rank_m5_amax_sharp"):
        v = d["boot"].get(k)
        if v:
            print("  %-22s mean %+.5f  95%% [%+.5f, %+.5f]  p<=0 %.3f"
                  % (k, v["mean"], v["lo95"], v["hi95"], v["p_le0"]))
    mr = d["mrr5_merge"]
    for k in ("rank_amax_k1", "rank_amax_k5", "rank_m5_amax_k5"):
        print("  %-22s mrr5 %.5f gain %+.5f" % (k, mr[k], 0.4 * 796 / 897 * mr[k]))

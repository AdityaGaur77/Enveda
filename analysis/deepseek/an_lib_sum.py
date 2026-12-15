import glob, os, json

W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/anlib"
for v in ["warm_train", "warm_train_ext", "cold_train", "cold_train_ext", "cold_ext"]:
    f = f"{W}/score_{v}.json"
    if not os.path.exists(f):
        print(v, "MISSING")
        continue
    d = json.load(open(f))
    m = d["mrr5_merge"]
    b = d["boot"]
    print(f"{v:16s} amax {m['rank_amax']:.5f} gain {0.4*(796/897)*m['rank_amax']:+.5f} | "
          f"m5_amax {m['rank_m5_amax']:.5f} gain {0.4*(796/897)*m['rank_m5_amax']:+.5f} | "
          f"m5_amean {m['rank_m5_amean']:.5f} gain {0.4*(796/897)*m['rank_m5_amean']:+.5f}")
    k = "rank_amax"
    if k in b:
        print(f"                 boot {k}: {b[k]['mean']:+.5f} [{b[k]['lo95']:+.5f},{b[k]['hi95']:+.5f}]")
    print(f"                 wall {d['wall_secs']:.0f}s")

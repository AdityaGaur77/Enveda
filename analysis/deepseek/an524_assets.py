import pandas as pd, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
W = Path(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work")
for n in ["an_slots_nb_warm.parquet", "an_slots_score_warm.json", "analog_testq.parquet",
          "analog_deployed_neighbors.parquet", "an_mix_present_plans.json", "big_depth_population.parquet"]:
    p = W / n
    print("\n##", n, p.exists(), p.stat().st_size if p.exists() else "")
    try:
        if p.suffix == ".parquet":
            df = pd.read_parquet(p)
            print("  shape", df.shape, "cols", list(df.columns)[:25])
            print(df.head(3).to_string()[:1500])
        elif p.suffix == ".json":
            import json
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                print("  keys", list(d)[:12])
                for k in list(d)[:3]:
                    v = d[k]
                    print("   ", k, type(v), (len(v) if hasattr(v, "__len__") else v))
                    if isinstance(v, list) and v:
                        print("    first", str(v[0])[:400])
            else:
                print("  list", len(d), str(d[0])[:400])
    except Exception as e:
        print("  ERR", e)

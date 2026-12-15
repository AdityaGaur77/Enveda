import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for name in ("analog_deployed_w4.json", "analog_deployed_w1.json"):
    d = json.loads((W / name).read_text())
    print("=" * 70)
    print(name, "pow", d["pow"], "n", d["n_tasks"])
    print("base mrr5", d["metrics"]["rank_model"]["mrr5"], "blend", d["metrics"]["rank_blend"]["mrr5"])
    top = sorted(d["mrr5_merge"].items(), key=lambda kv: -kv[1])[:14]
    for k, v in top:
        print(f"  {k:26s} {v:.5f}  gain {0.4 * 796 / 897 * v:+.5f}")
    print("boot keys:", list(d["boot"])[:20])

import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
W = Path(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work")
d = json.loads((W/"an_gate_main.json").read_text(encoding="utf-8"))
print("keys", list(d))
for k, v in d.items():
    if k in ("undo_arm", "aucs", "primary"):
        continue
    print(k, "=", str(v)[:600])
print("\nundo_arm rows:")
for r in d.get("undo_arm", []):
    print(f"  {r['gate'][:52]:52s} half={r['half']:4s} n={r['n']:3d} ch={r['changed']:3d} W={r['W']:3d} L={r['L']:3d} r1w={r['rank1_win']:2d} r1l={r['rank1_loss']:2d} d={r['delta']:+.5f} [{r['lo']:+.5f},{r['hi']:+.5f}]")

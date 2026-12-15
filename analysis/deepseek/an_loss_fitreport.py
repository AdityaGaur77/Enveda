"""Summarize the train fit curves for the report."""
import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
fit = json.loads((ROOT / "analysis/deepseek/work/an_loss_trainfit.json").read_text(encoding="utf-8"))
print("n_mols", fit["n_mols"], "skipped", fit["skipped"])
for n, c in fit["curve"].items():
    print(f"\n== {n}  has {c['n_has']} ({c['has_rate']:.4f})")
    for r in c["rows"]:
        p = f"{r['precision']:.3f}" if r["precision"] is not None else "  -  "
        q = f"{r['recall']:.4f}" if r["recall"] is not None else "  -  "
        print(f"  floor {r['floor']:<6} fired {r['fired']:>7} prec {p} rec {q} rate {r['fire_rate']:.4f}")
    print("  pick", c["pick"], " pick95", c["pick95"])

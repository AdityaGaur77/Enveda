"""Build the sensitivity fit JSON: pick95 floors + h2o18 admitted at precision 0.80."""
import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
p = ROOT / "analysis/deepseek/work/an_loss_trainfit.json"
fit = json.loads(p.read_text(encoding="utf-8"))

# stricter floors where available
for n, c in fit["curve"].items():
    if c.get("pick95"):
        c["pick"] = c["pick95"]
# admit h2o18 at floor 0.5 (precision 0.795, recall 0.0356) - the loose bar
h = fit["curve"]["h2o18"]
row = [r for r in h["rows"] if r["floor"] == 0.5][0]
h["pick"] = row

out = ROOT / "analysis/deepseek/work/an_loss_trainfit_loose.json"
out.write_text(json.dumps(fit, indent=2), encoding="utf-8")
for n, c in fit["curve"].items():
    pk = c.get("pick")
    print(n, "floor", pk["floor"] if pk else None,
          "prec", round(pk["precision"], 3) if pk else None)
print("saved", out)

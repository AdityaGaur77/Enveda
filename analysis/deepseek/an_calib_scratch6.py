"""SCRATCH 6 (an_calib): extract the exact rows cited in the report from the eval JSONs."""
import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
ev = json.load(open(W / "an_calib_eval.json", encoding="utf-8"))
ev2 = json.load(open(W / "an_calib_eval2.json", encoding="utf-8"))


def fmt(r):
    return (f"{r['label']}: fit {r['d_fit']} ({r['fit_fired']}f {r['fit_w']}W/{r['fit_l']}L) | "
            f"test {r['test']['d']} [{r['test']['lo']},{r['test']['hi']}] "
            f"{r['test']['wins']}W/{r['test']['losses']}L/{r['test']['ties']}T {r['test']['fired']}f | "
            f"full {r['full']['d']} [{r['full']['lo']},{r['full']['hi']}] "
            f"{r['full']['wins']}W/{r['full']['losses']}L {r['full']['fired']}f")


for r in ev:
    if r["name"] in ("s12err", "s13err", "s13tan", "s13own", "s13only13", "hedge"):
        print(fmt(r))
print("---")
for r in ev:
    if r["name"] == "x23" and r["p"] in ({"lo": 0.0, "hi": 0.55, "e": "none"}, {"lo": 0.3, "hi": 0.55, "e": "none"},
                                         {"lo": 0.0, "hi": 0.55, "e": "t3"}, {"lo": 0.55, "hi": 1.01, "e": "none"}):
        print(fmt(r))
print("unions:")
for r in ev:
    if r["name"] == "union":
        print(fmt(r))
print("--- eval2 (real vs proxy) ---")
for r in ev2:
    print(fmt(r))

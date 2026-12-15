import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
r = json.load(open(W / "t13s_price.json"))
d = json.load(open(W / "t13s_defaults.json"))
for tag in ("pre", "postwcap"):
    print("==", tag)
    for k in ("A", "A_place", "B", "B_place"):
        x = r[tag][k]
        print(" %-8s best %s | ctrl mean %+0.3f p95 %+0.3f | p %.3f | fires fit/test %d/%d" %
              (k, x["best"], x["ctrl_mean"], x["ctrl_p95"], x["p_ge"], x["fires_fit"], x["fires_test"]))
    print(" jitter", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in r[tag]["jitter"]["by_sigma"].items()},
          "fit-sel", r[tag]["jitter"]["fit_selected"], {k: round(v, 3) for k, v in r[tag]["jitter"]["chosen"].items()})
print("\ndefaults blend:", [(x["lam"], round(x["units"], 3), round(x["fit"], 3), round(x["test"], 3)) for x in d["blend"]])
print("argmax1", d["argmax1"])
print("capB", d["capB"], "\ncapA", d["capA"])
print("revB best", d["revB"]["best"], "p", d["revB"]["p_ge"])
print("revA best", d["revA"]["best"], "p", d["revA"]["p_ge"])

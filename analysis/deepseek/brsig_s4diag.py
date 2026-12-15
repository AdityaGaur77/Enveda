import sys
sys.path.insert(0, r"C:/Users/adity/Downloads/Enveda/analysis/deepseek")
from brsig_price import Bench, chem, implied_neutral, ADUCT

B = Bench()
formula, exactmass = chem()


def errs_of(mass, specs):
    out = []
    for ad, prec, ce, mx in specs:
        if ad not in ADUCT:
            continue
        m = implied_neutral(ad, prec)
        if m is None or m <= 0:
            continue
        out.append((ad, abs(mass - m) / m * 1e6))
    return out


stat = dict(truth_ok=0, truth_bad=0, lead_ok=0, lead_bad=0, chal_ok=0, chal_bad=0,
            diff_formula=0, lead_bad_chal_ok=0, truth_bad_chal_ok=0, multi=0)
bad_examples = []
for r in B.rows:
    li, ci = r["lead_i"], r["chal_i"]
    fl = formula(r["smis"][li])
    if ci is not None and fl != formula(r["smis"][ci]):
        stat["diff_formula"] += 1
    n_usable = sum(1 for ad, *_ in r["specs"] if ad in ADUCT)
    if n_usable < 2:
        continue
    stat["multi"] += 1
    if r["truth_in"]:
        ti = r["keys"].index(r["truth"])
        e = errs_of(exactmass(r["smis"][ti]), r["specs"])
        if e and max(x[1] for x in e) <= 20:
            stat["truth_ok"] += 1
        else:
            stat["truth_bad"] += 1
            bad_examples.append(("truth", r["qk"], r["set"], e))
    el = errs_of(exactmass(r["smis"][li]), r["specs"])
    lok = bool(el) and max(x[1] for x in el) <= 20
    stat["lead_ok" if lok else "lead_bad"] += 1
    if ci is not None:
        ec = errs_of(exactmass(r["smis"][ci]), r["specs"])
        cok = bool(ec) and max(x[1] for x in ec) <= 20
        stat["chal_ok" if cok else "chal_bad"] += 1
        if lok is False and cok:
            stat["lead_bad_chal_ok"] += 1
print(stat)
print("bad truth examples:", bad_examples[:6])

import json
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
for tag in ("gl", "ice"):
    try:
        m = json.load(open(W + f"brsig_{tag}_out.json.meta.json"))
        print(tag, {k: m.get(k) for k in ("status", "n_mols", "n_mols_covered", "n_mols_scored", "n_scored", "n_pred", "n_pred_fail", "n_bad_smiles")})
        errs = m.get("errors") or []
        print("  errors:", len(errs))
        for e in errs[:6]:
            print("   ", e[:160])
    except FileNotFoundError as e:
        print(tag, "no meta yet")

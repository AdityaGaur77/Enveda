"""Audit the 'retired' labels: does the knob's token exist anywhere in kz's code?

Run: py -3.14 -X utf8 analysis/deepseek/arms_audit.py
"""
import json, re
from pathlib import Path

NB = Path(r"kaggle/p514-kz/casmi26-p514-kz.ipynb")
nb = json.loads(NB.read_text(encoding="utf-8"))
code = "\n".join("".join(c.get("source", "")) for c in nb["cells"] if c.get("cell_type") == "code")

TOKENS = [
    # ref -> token that would prove the edited code is present in kz
    ("58224274 NP_PROMO_MARGIN", r"PROMO_MARGIN"),
    ("57362608 gen_n_analog", r"n_analog"),
    ("57340301 engine-2 GBM", r"max_depth"),
    ("57023539 FRAG_LAM", r"FRAG_LAM"),
    ("57063642 MassBank filter", r"MassBank"),
    ("57064564 EXT_BONUS", r"EXT_BONUS"),
    ("57096475 ALPHA 0.6", r"\bALPHA\b"),
    ("57096476 PubChem join", r"POP_LAM|PubChem"),
    ("57099114 fusion window 40", r"shortlist|WINDOW\s*=\s*40"),
    ("57133797 library shield", r"LIB_HIT_GATE|LIB_TAU|shield"),
    ("57143816 MetFrag gap", r"MetFrag|metfrag"),
    ("57143819 fragment on ICEBERG", r"ICE"),
    ("57181581 group fallback", r"fallback"),
    ("57218552 e2rank2 MODE", r"e2rank2|rank2e1"),
    ("57421529 FPNet retrain", r"fpnet|FPNet"),
    ("57895336 w_ours", r"w_ours"),
    ("57622025 NEURAL_WEIGHT/offset", r"NEURAL_WEIGHT"),
    ("57064051 tail union", r"tail\s*union|Tanimoto"),
]

for name, pat in TOKENS:
    hits = []
    for m in re.finditer(pat, code):
        ln = code[:m.start()].count("\n")
        hits.append(code.splitlines()[ln].strip()[:110])
    print(f"\n{name}: {len(hits)} hit(s) for /{pat}/")
    for h in hits[:4]:
        print("   ", h)

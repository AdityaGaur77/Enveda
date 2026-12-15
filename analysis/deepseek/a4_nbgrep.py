import json, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
NB = r"C:\Users\adity\Downloads\Enveda\kaggle\p524\casmi26-p524.ipynb"
nb = json.load(open(NB, encoding="utf-8"))
pats = [
    (r"M\+Na|M\+K|M\+NH4|M\+Cl|CH2O2|HCOO", "rare adducts"),
    (r"collision_energy", "collision energy"),
    (r"ionization_mode|negative|positive", "ion mode"),
    (r"instrument", "instrument"),
    (r"ADDUCT|adduct_mass|adducts\s*=|ADDUCT", "adduct tables"),
    (r"for .*(spectrum|spec|row)", "spectra loops"),
    (r"\bmerge|combined|concat", "merge/combine"),
]
seen = {}
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    for pat, label in pats:
        for m in re.finditer(pat, src):
            s = max(0, m.start() - 120); e = min(len(src), m.end() + 160)
            snippet = src[s:e].replace("\n", " ⏎ ")
            key = (label, snippet[:180])
            if key not in seen:
                seen[key] = i
for (label, snippet), cell in sorted(seen.items(), key=lambda kv: (kv[1], kv[0][0])):
    print(f"[cell {cell:3d}] {label}: …{snippet}…")

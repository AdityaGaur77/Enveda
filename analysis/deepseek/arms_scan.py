import json, re
from pathlib import Path

NBS = {
    "ref_kz": Path(r"ref_notebooks/p514/casmi26-0-514-exp355-ice-gl-guarded-h1n1/casmi26-0-514-exp355-ice-gl-guarded-h1n1.ipynb"),
    "kaggle_kz": Path(r"kaggle/p514-kz/casmi26-p514-kz.ipynb"),
}
pats = [r"_AP_KEEP1\s*=\s*True", r"^\s*LIB_HIT_GATE\s*=.*$", r"^\s*TAU\s*=.*$", r"^\s*K_PEAKS\s*=.*$",
        r"^\s*LIB_TAU\s*=.*$", r"^\s*_NNET_LAM\s*=.*$", r"^\s*VARIANT\s*=.*$", r"^\s*CUSTOM\s*=.*$",
        r"VT_RULE\s*=.*$", r"'kmax'\s*:\s*\d+", r"'c1'\s*:\s*[0-9.]+"]
for tag, p in NBS.items():
    print("="*30, tag, p.exists())
    if not p.exists():
        continue
    nb = json.loads(p.read_text(encoding="utf-8"))
    cells = ["".join(c.get("source", "")) for c in nb["cells"] if c.get("cell_type") == "code"]
    print("code cells", len(cells), "chars", sum(map(len, cells)))
    for pat in pats:
        hits = []
        for i, s in enumerate(cells):
            for m in re.finditer(pat, s, re.M):
                ln = s[:m.start()].count("\n") + 1
                line = s.splitlines()[ln-1]
                hits.append((i, ln, line))
        print(f"\nPAT {pat}  -> {len(hits)}")
        for h in hits[:8]:
            print("   cell", h[0], "line", h[1], repr(h[2]))

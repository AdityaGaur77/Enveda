import json, difflib, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = Path(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek")
d = json.loads((OUT / "_an524_cells.json").read_text(encoding="utf-8"))
byhash = {}
for nb, cells in d.items():
    for c in cells:
        byhash.setdefault(c["h"], c)


def get(h):
    return byhash[h]


def ud(a, b, la, lb, n=6, cap=3000):
    x = list(difflib.unified_diff(a.splitlines(), b.splitlines(), fromfile=la, tofile=lb, lineterm="", n=n))
    if len(x) > cap:
        x = x[:cap] + [f"...[{len(x)-cap} more]"]
    return "\n".join(x)


out = []
out.append("### A. p521[4893a5a402b2] -> base[ed46014f3029]  (+8 lines, 263->271)")
out.append(ud(get("4893a5a402b2")["src"], get("ed46014f3029")["src"], "p521:32", "base:32"))
out.append("\n\n### B. p521[555c58ba8647] -> base[4a46ed9a3512]  (144->154)")
out.append(ud(get("555c58ba8647")["src"], get("4a46ed9a3512")["src"], "p521:35", "base:38"))
out.append("\n\n### C. base[4a46ed9a3512] -> kozy[5941be0e8032]  (154->87? same-ish analog insert)")
out.append(ud(get("4a46ed9a3512")["src"], get("5941be0e8032")["src"], "base:38", "kozy:37"))
out.append("\n\n### D. base[f15f87b3a0aa] -> kozy[5941be0e8032]  (analog insert, 87 lines each)")
out.append(ud(get("f15f87b3a0aa")["src"], get("5941be0e8032")["src"], "base:39", "kozy:37"))

for h, tag in [("01529a776b24", "snapshot"), ("f15f87b3a0aa", "analog-insert base"),
               ("f0d72dbb7cb7", "weak-group"), ("62826e24007a", "STRAT"),
               ("5941be0e8032", "kozy analog insert C"), ("64caad4f860c", "roma parallax")]:
    out.append(f"\n\n### FULL CELL {tag} [{h}] ({get(h)['n']} lines)")
    out.append(get(h)["src"])

(OUT / "_an524_detail.txt").write_text("\n".join(out), encoding="utf-8")
print("wrote", len("\n".join(out)))

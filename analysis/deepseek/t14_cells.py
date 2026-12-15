"""t14_cells.py - verify the cell diffs that define each 12-13/12-14 candidate.

For every kaggle/p531* kernel in the list, print:
  - cell count
  - C2_CAP line (arm a / c caps)
  - the sel line (arm-b slice caps)
  - whether the c13 V10-ratio guard is present (line with `rc[0] >=`)
  - whether a V11-TNP swap is present in the e160 cell (cell 37)
  - whether a neon17 tail cell is appended (KEEP1)
  - whether the px (published-example demote) block is appended
Output: analysis/deepseek/work/t14_cells.txt
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "work", "t14_cells.txt")

VARIANTS = ["p531s", "p531r2w", "p531wcap", "p531wca", "p531tnc", "p531tnw",
            "p531wc50", "p531wcu", "p531wc50n", "p531wc50w", "p531wcn", "p531wcn50",
            "p531px", "p531wcg", "p531wc50ng", "p531wc50g", "p531wcg15"]

def nb_path(slug):
    d = os.path.join(ROOT, "kaggle", slug)
    if not os.path.isdir(d):
        return None
    for f in os.listdir(d):
        if f.endswith(".ipynb"):
            return os.path.join(d, f)
    return None

def cellsrc(cell):
    s = cell.get("source")
    if isinstance(s, list):
        return "".join(s)
    return s or ""

lines = []
for slug in VARIANTS:
    p = nb_path(slug)
    if not p:
        lines.append(f"{slug}: NO NOTEBOOK")
        continue
    nb = json.load(open(p, encoding="utf-8"))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    joined = [cellsrc(c) for c in cells]
    full = "\n<<<CELL>>>\n".join(joined)
    info = {}
    m = re.search(r"C2_CAP\s*=\s*([^\n]+)", full)
    info["c2cap"] = m.group(1).strip() if m else "-"
    m = re.search(r"sel = ([^\n]+)", full)
    info["sel"] = m.group(1).strip() if m else "-"
    info["guard"] = "YES" if re.search(r"rc\[0\]\s*>=\s*[0-9.]+\s*\*\s*rl\[0\]", full) else "no"
    m = re.search(r"rc\[0\]\s*>=\s*([0-9.]+)\s*\*\s*rl\[0\]", full)
    info["guard_t"] = m.group(1) if m else ""
    info["tnp"] = "YES" if re.search(r"v11tnp|V11TNP|v11_tnp|tnp", full, re.I) else "no"
    info["neon"] = "YES" if re.search(r"neon17_cell|_NEON_Z", full) else "no"
    info["px"] = "YES" if re.search(r"\[px\]", full) else "no"
    # the sel line: report the actual caps in the slices
    m = re.search(r"sel = fires\[C2_ARM\]([^\n]+)", full)
    info["sel_full"] = m.group(1).strip() if m else "-"
    lines.append(f"{slug}: cells={len(cells)} C2_CAP=[{info['c2cap']}] guard={info['guard']}{info['guard_t']} "
                 f"tnp={info['tnp']} neon={info['neon']} px={info['px']}")
    lines.append(f"    sel: {info['sel_full'][:400]}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))

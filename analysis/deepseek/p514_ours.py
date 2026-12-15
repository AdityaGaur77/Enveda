"""Dump our a511-nist code cells, and diff the shared/whole-notebook text against each p514 notebook."""
import difflib
import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/p514/work"
OURS = ROOT / "kaggle/a511-nist/casmi26-a511-nist.ipynb"

NAMES = ["casmi26-0-514-exp355-ice-gl-guarded-h1n1",
         "casmi26-0-514-what-moved-the-board-78-arms",
         "casmi26-exp365-parent512-icegl065-r1lock",
         "casmi26-exp367-0514-top40-lam06",
         "casmi26-exp369-0514-nlcr1-gl065",
         "casmi-e120-verbatim-aditya-0514-icegl"]


def cells_of(p):
    nb = json.loads(Path(p).read_text(encoding="utf-8"))
    return [("".join(c.get("source", "")), c.get("cell_type")) for c in nb["cells"]]


def norm(s):
    """Code identity ignoring whitespace and comments: what a knob-diff should compare."""
    out = []
    for ln in s.splitlines():
        ln = ln.split("#", 1)[0].strip()
        if ln:
            out.append(re.sub(r"\s+", " ", ln))
    return out


def main():
    d = W / "OURS"
    d.mkdir(parents=True, exist_ok=True)
    oc = cells_of(OURS)
    code = [s for s, t in oc if t == "code"]
    for k, s in enumerate(code):
        (d / f"c{k:02d}.py").write_text(s, encoding="utf-8")
    print(f"OURS a511-nist: {len(oc)} cells, {len(code)} code")

    our_cfg = norm(code[0])
    print("\n--- config cell 0: ours vs each p514 notebook (normalised, comment-stripped) ---")
    for n in NAMES:
        p = ROOT / "ref_notebooks/p514" / n / f"{n}.ipynb"
        c = [s for s, t in cells_of(p) if t == "code"]
        other = norm(c[0])
        same = sum(1 for a, b in zip(our_cfg, other) if a == b)
        print(f"  {n:52s} cell0 lines {len(our_cfg)} vs {len(other)}; identical-prefix lines {same}"
              f"; jaccard {len(set(our_cfg) & set(other)) / max(len(set(our_cfg) | set(other)), 1):.2f}")

    print("\n--- which of our code cells appear (normalised, >=92% similar) in kz exp355 ---")
    p = ROOT / "ref_notebooks/p514" / NAMES[0] / f"{NAMES[0]}.ipynb"
    kz = [s for s, t in cells_of(p) if t == "code"]
    kzn = [norm(x) for x in kz]
    for i, s in enumerate(code):
        sn = norm(s)
        best, bi = 0.0, -1
        for j, t in enumerate(kzn):
            r = difflib.SequenceMatcher(None, sn, t).ratio()
            if r > best:
                best, bi = r, j
        flag = "MATCH" if best >= 0.92 else "     "
        head = next((ln for ln in s.splitlines() if ln.strip()), "")[:58]
        print(f"  {flag} ours c{i:02d} -> kz c{bi:02d} sim={best:.2f}  {head}")


if __name__ == "__main__":
    main()

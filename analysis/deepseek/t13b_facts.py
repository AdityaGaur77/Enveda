"""T13_BLIND facts probe: ICE-blind (arm-a) region on r5 clean, and cell-41 knobs of the base."""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import n1_leakfree as n  # noqa: E402


def knob_lines(nbdir):
    p = glob.glob(str(ROOT / nbdir / "*.ipynb"))[0]
    nb = json.load(open(p, encoding="utf8"))
    s = "\n".join(nb["cells"][41]["source"])
    return [l.strip() for l in s.split("\n") if ("C2_CAP" in l or "C2_ARM =" in l or "C2_LIB_GUARD" in l)] + \
           [f"cells={len(nb['cells'])}"]


c41 = n.load_c41()
Q, spectra = n.load_lists(c41, "nnpop")
n.prepare_votes(Q, c41)
blind = [d for d in Q if not d["has_mh"] and len(d["S"]) >= 2]
covered = [d for d in Q if d["has_mh"] and len(d["S"]) >= 2]
print("base p531wcap knobs:", knob_lines("kaggle/p531wcap"))
print("base p531r2b  knobs:", knob_lines("kaggle/p531r2b"))
print("lists", len(Q), "blind(no [M+H]+)", len(blind), "covered", len(covered))
print("blind weak", sum(d["weak"] for d in blind), "truth present", sum(d["t"] > 0 for d in blind),
      "truth@1", sum(d["t"] == 1 for d in blind))
for d in blind:
    L = d["S"]
    lead = L[0]
    fl = d["formula"][0]
    same = [(i + 1, s) for i, s in enumerate(L[1:], 1) if s not in ("", "C", "CC", "CCC") and fl and d["formula"][i] == fl]
    cands = []
    for rk, s in same:
        if d["metric"][rk - 1] == d["metric"][0]:
            continue
        rc = [d["raw"][m].get(s, float("nan")) for m in n.MODELS]
        rl = [d["raw"][m].get(lead, float("nan")) for m in n.MODELS]
        if not all(x > y for x, y in zip(rc, rl)):
            continue
        cands.append(dict(rank=rk, smi=s))
    print(f"  {d['qk']} weak={d['weak']} t={d['t']} n={len(L)} same={len(same)} agree_cands={len(cands)} "
          f"keys_uniq={len(set(k for k in d['metric'] if k))}")

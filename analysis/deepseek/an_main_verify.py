"""Cross-check every number in the an_main.md tables against work/anmain/an_main_bench.json."""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = ROOT / "analysis/deepseek/work/anmain"
MD = (ROOT / "analysis/deepseek/an_main.md").read_text(encoding="utf-8")
J = json.loads((OUT / "an_main_bench.json").read_text(encoding="utf-8"))
Q = 0.4 * 796 / 897
NBOOT, SEED = 4000, 17


def mrr(r):
    r = np.asarray(r, float)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def stats(block):
    n = block["n"]
    arms = block["arms"]
    ref = arms["N-1c lam 0.35 (shipped)"]["ranks"]
    rm = mrr(ref)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, n, size=(NBOOT, n))
    out = {}
    for name, d in arms.items():
        r = np.asarray(d["ranks"], float)
        m = mrr(r)
        boot = m[draws].mean(1) - rm[draws].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[name] = dict(mrr=m.mean(), d=m.mean() - rm.mean(), lo=lo, hi=hi,
                         board=Q * (m.mean() - rm.mean()),
                         top1=np.mean(r == 1), top5=np.mean((r >= 1) & (r <= 5)))
    return out


NAMES = {
    "λ 0.35 (shipped)": "N-1c lam 0.35 (shipped)",
    "λ 0.2": "N-1c lam 0.2",
    "λ 0.25": "N-1c lam 0.25",
    "λ 0.45": "N-1c lam 0.45",
    "λ 0.5": "N-1c lam 0.5",
    "λ 0.75": "N-1c lam 0.75",
    "λ 1.0": "N-1c lam 1.0",
    "λ .35 + 0.05·A (full; 2-5 same to 2 dp)": "lam .35 + 0.05*A (full)",
    "λ .35 + 0.1·A (full)": "lam .35 + 0.1*A (full)",
    "λ .35 + 0.1·A (2-5)": "lam .35 + 0.1*A (ranks 2-5)",
    "λ .35 + 0.15·A (2-5)": "lam .35 + 0.15*A (ranks 2-5)",
    "λ .35 + 0.25·A (2-5)": "lam .35 + 0.25*A (ranks 2-5)",
    "λ .35 + 0.5·A (2-5)": "lam .35 + 0.5*A (ranks 2-5)",
    "λ .35 + 1.0·A (2-5)": "lam .35 + 1.0*A (ranks 2-5)",
    "A only, μ 0.25 (2-5)": "A only 0.25 (ranks 2-5)",
    "λ .35 + 0.05·A (full = 2-5)": "lam .35 + 0.05*A (full)",
}


def section(text, header):
    m = re.search(header, text)
    assert m, header
    body = text[m.end():]
    return body.split("\n## ")[0]


def blocks(sec_text, marker):
    """Split a section into (base, rows) at the '**primary'/'**secondary' bold header lines."""
    out = []
    cur = None
    for line in sec_text.splitlines():
        low = line.lower()
        if "**primary `final_rank`**" in low:
            cur = "final_rank"
            out.append((cur, []))
            continue
        if "**secondary `fused_rank`**" in low:
            cur = "fused_rank"
            out.append((cur, []))
            continue
        if cur and line.startswith("|") and not line.startswith("|---") and not line.startswith("| arm"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) >= 3 and cells[0]:
                out[-1][1].append(cells)
    return out


def num(s):
    s = s.replace("−", "-").replace("**", "").strip()
    m = re.match(r"[-+]?\d*\.?\d+", s)
    return float(m.group()) if m else None


def check(cells, s, with_top1):
    label = cells[0]
    if label not in NAMES:
        return [f"unknown row {label!r}"]
    exp = s[NAMES[label]]
    errs = []
    got = {"mrr": num(cells[1])}
    mm = re.search(r"\[([^,]+),([^\]]+)\]", " ".join(cells))
    if mm:
        got["d"] = num(cells[2])
        got["lo"], got["hi"] = num(mm.group(1)), num(mm.group(2))
    if cells[3] != "—":
        got["board"] = num(cells[3])
    got["top5"] = num(cells[5] if with_top1 else cells[4])
    if with_top1:
        got["top1"] = num(cells[4])

    checks = [("mrr", exp["mrr"]), ("top5", exp["top5"])]
    if "d" in got:
        checks += [("d", exp["d"]), ("lo", exp["lo"]), ("hi", exp["hi"])]
    if "board" in got:
        checks += [("board", exp["board"])]
    if with_top1:
        checks += [("top1", exp["top1"])]
    for key, want in checks:
        v = got[key]
        tol = 0.00051 if key in ("top1", "top5") else 0.00015
        if v is None or abs(v - want) > tol:
            errs.append(f"{key} md {v} vs json {want:+.4f}")
    return errs


S = {b: stats(J[b]) for b in ("final_rank", "fused_rank")}
fails = 0
for b, rows in blocks(section(MD, r"## 2\. The λ arms"), "x"):
    for cells in rows:
        e = check(cells, S[b], with_top1=True)
        if e:
            fails += 1
            print(f"FAIL §2 [{b}] {cells[0]}: {e}")
for b, rows in blocks(section(MD, r"## 3\. The deployed analogue"), "x"):
    for cells in rows:
        e = check(cells, S[b], with_top1=False)
        if e:
            fails += 1
            print(f"FAIL §3 [{b}] {cells[0]}: {e}")
print("table check failures:", fails)

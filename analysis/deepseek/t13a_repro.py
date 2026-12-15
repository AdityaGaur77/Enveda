"""T13_ARMC reproduction: enable arm c on a 3-molecule fixture and show what the cell does.

Fixture mimics a hidden-set run: for each molecule the agree merge promoted a candidate to
rank 1 (submission_before_agree vs submission_pre_overlay), and the promotion survived into
the final list (submission.csv). C2_ARM='c' is then the literal "enable arm c" change.

Same fixture with C2_ARM='a' is the control: the cell writes its swap, so the fixture itself
is usable. Run: python analysis/deepseek/t13a_repro.py
"""
import json
import shutil
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "analysis/deepseek/work/t13a_repro"

# three real r5 candidate SMILES per list, distinct metric keys
S = [
    ["CN1CC[C]23[CH]4[CH](CC[C]2(C1CC5=C3(C(=C(C=C5)O)O4)O)OCCOCCOCCOCCOCCOCCOCCOC",
     "C[CH]1C[CH]([CH]([CH](O1)O[CH]2[CH](C(=O)[CH](C(=O)O[CH]([C]3(C(=O)[C](O3)([CH](C[C]2(C)OC)C)O)C)C=C)C)C)OC(=O)C)N(C)C",
     "CC[CH]1[CH]2[C](O2)(C[CH](C[CH]([CH]3[CH](C[CH]([C](O3)(C(=O)C(=O)N4CCCC[CH]4C(=O)OCC[CH](CC1=O)O)O)C)OC)OC)C)C"],
    ["C[CH](CCC(=O)NCC(=O)O)[CH]1CC[CH]2[C]1(CC[CH]3[CH]2C[CH]([CH]4[C]3(CCC(C4)O[CH]5[CH]([CH]([CH]([CH](O5)C(=O)O)O)O)O)C)O)C",
     "CC1=C2[CH](C(=O)[C]3([CH](C[CH]4[C]([CH]3[CH]([C](C2(C)C)(C[CH]1OC[CH](C)[CH](C)NC(=O)OC(C)(C)C)O)OC(=O)C)(CO4)O)O)C)O",
     "CC=C(C)[CH]([CH](C)C=C)[CH]([CH](CC=C1C(=C(C(=C(N1)OC)C)C)O)OC)O[CH]2[CH]([CH]([CH]([CH](O2)C(=O)O)O)O)O"],
    ["C1CC[CH]2[CH](C1)[CH]3[CH]2[CH]4[CH]3[CH]5[CH]4[CH]6[CH]5CC6",
     "COC1=C(C=C(C=C1)C2=NC3=C(N2)C=CC(=C3)O)O",
     "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"],
]

ids = ["m_000", "m_001", "m_002"]
final, pre, post = [], [], []
for i, (m, smis) in enumerate(zip(ids, S)):
    a, b, c = smis
    final.append((m, ";".join([b, a, c])))       # final leader = promoted b
    pre.append((m, ";".join([a, b, c])))         # pre-merge leader = a
    post.append((m, ";".join([b, a, c])))        # right after the agree merge = b on top


def setup():
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    pd.DataFrame(final, columns=["molecule_id", "smiles"]).to_csv(WORK / "submission.csv", index=False)
    pd.DataFrame(pre, columns=["molecule_id", "smiles"]).to_csv(WORK / "submission_before_agree.csv", index=False)
    pd.DataFrame(post, columns=["molecule_id", "smiles"]).to_csv(WORK / "submission_pre_overlay.csv", index=False)
    pd.DataFrame(pre, columns=["molecule_id", "smiles"]).to_csv(WORK / "submission_before_vt.csv", index=False)


def load_c41():
    p = next((ROOT / "kaggle/p531wcap").glob("*.ipynb"))
    nb = json.loads(p.read_text(encoding="utf8"))
    src = "".join(nb["cells"][41]["source"])
    g = {"__name__": "c2_test", "IS_RERUN": True, "NB_T0": time.time()}
    exec(src, g)
    return g


def state():
    # every candidate scored; the two orders differ so arm a/b have candidates too
    raw = {}
    for n in ("_v10_out", "_v9_out", "_cp_out", "_v11_out"):
        raw[n] = {}
    out = {}
    for m, smis in zip(ids, S):
        for n in ("_v10_out", "_v9_out", "_cp_out", "_v11_out"):
            out.setdefault(n, {})[m] = {s: float(k) for k, s in enumerate(smis)}
    out["_audit"] = {"status": "applied"}
    return out


def run(arm):
    setup()
    g = load_c41()
    g["C2_ARM"] = arm
    g["C2_CAP"] = {"a": 15, "b": 15, "c": 25}[arm]
    g.update(IS_RERUN=True, NB_T0=time.time() - 1800, _C2_E160_STATE=state())
    before = (WORK / "submission.csv").read_text(encoding="utf8")
    err = None
    try:
        audit = g["_c2_run"](work=str(WORK), g=g)
    except Exception as ex:  # noqa: BLE001 - the point of the run
        audit, err = None, repr(ex)[:300]
    after = (WORK / "submission.csv").read_text(encoding="utf8")
    aj = None
    ap = WORK / f"c2{arm}_real_audit.json"
    if ap.is_file():
        aj = json.loads(ap.read_text(encoding="utf8"))
    return dict(arm=arm, raised=err, submission_changed=before != after,
                audit={k: aj[k] for k in ("reason", "changed", "fallback_unchanged", "written")} if aj else None,
                stats=(aj or {}).get("stats"), fired_n=len((aj or {}).get("fired") or []))


if __name__ == "__main__":
    res = [run("c"), run("a"), run("b")]
    print(json.dumps(res, indent=1)[:4000])
    (ROOT / "analysis/deepseek/work/t13a_repro.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf8")

"""C14_E: price the arm-b `fused > 0` gate with ICE/GL put back, using the REAL cell 41 of kaggle/p531wcap.

r5 clean 116 lists (n1_leakfree loader, sanpier order + nnpop sensitivity). The r5 bench normally has no ICE/GL,
so its fused margin is neural-only and `fused > 0` can never bind there. Here the cached ICE/GL outputs
(work/brsig_ice_out*.json, work/brsig_gl_out.json; same engines, run offline on the r5 candidates) are injected
as _ice_out/_gl_out, so the shipped 6P/5P fused margin and the shipped has_i/has_g branch are computed.
Variants (one source edit each on the real cell):
  base   = shipped wcap cell 41
  nogate = arm b keeps 4/4 lists whose ICE/GL-fused margin is <= 0
Output: work/c14_e_price.json
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import n1_leakfree as N  # noqa: E402

ROOT = here.parents[1]
GATE = "            if arm == 'b' and not fused > 0:\n                continue\n"


def load_cell(edit=None):
    nb = json.loads(next((ROOT / "kaggle/p531wcap").glob("*.ipynb")).read_text(encoding="utf8"))
    src = "".join(nb["cells"][41]["source"])
    if edit:
        assert src.count(edit[0]) == 1, edit[0]
        src = src.replace(*edit)
    g = {"__name__": "c2_test", "IS_RERUN": True, "NB_T0": time.time()}
    exec(compile(src, "c41", "exec"), g)
    return g


def ice_gl():
    ice = json.load(open(here / "work/brsig_ice_out.json"))
    for k, v in json.load(open(here / "work/brsig_ice_out2.json")).items():
        dst = ice.setdefault(k, {})
        for s, x in v.items():
            if x is not None or s not in dst:
                dst[s] = x
    return ice, json.load(open(here / "work/brsig_gl_out.json"))


def run(g, Q, ice, gl, key_of):
    formula, key = g["_c2_chem"]()
    S = {f"_{m}_out": {d["qk"]: d["raw"][m] for d in Q} for m in N.MODELS}
    # cache SMILES spelling can differ from the list's: map through the metric key
    S["_ice_out"], S["_gl_out"] = {}, {}
    for name, src in (("_ice_out", ice), ("_gl_out", gl)):
        for d in Q:
            by_key = {}
            for s, x in (src.get(d["qk"]) or {}).items():
                if x is not None and math.isfinite(float(x)):
                    by_key.setdefault(key_of(s), float(x))
            S[name][d["qk"]] = {s: by_key.get(k) for s, k in zip(d["S"], d["metric"])}
    final = {d["qk"]: list(d["S"]) for d in Q}
    out, st = g["_c2_neural"]("b", final, S, {}, None, formula, key, float("inf"))
    return out, dict(st), S


def main():
    rng = np.random.default_rng(1214)
    base_g = load_cell()
    nogate_g = load_cell((GATE, ""))
    ice, gl = ice_gl()
    _, key_of = base_g["_c2_chem"]()
    res = {}
    for order in ("san", "nnpop"):
        Q, _ = N.load_lists(base_g, order)
        fm = {d["qk"]: d for d in Q}
        b_out, b_st, S = run(base_g, Q, ice, gl, key_of)
        n_out, n_st, _ = run(nogate_g, Q, ice, gl, key_of)
        cov = {q: (any(v is not None for v in S["_ice_out"][q].values()), any(v is not None for v in S["_gl_out"][q].values()))
               for q in fm}
        b_ids = {e["mid"] for e in b_out}
        add = [e for e in n_out if e["mid"] not in b_ids]
        covered = [d for d in Q if any(cov[d["qk"]])]

        def rows(es):
            return [dict(qk=e["mid"], fused=e["metric"], agreed=e["second"], branch=e["branch"], weak=fm[e["mid"]]["weak"],
                         truth_rank=fm[e["mid"]]["t"], delta=N.delta_for(fm[e["mid"]], 2), half=fm[e["mid"]]["h"]) for e in es]
        r = dict(lists=len(Q), covered=len(covered), ice_cov=sum(a for a, _ in cov.values()), gl_cov=sum(b for _, b in cov.values()),
                 base_stats=b_st, nogate_stats=n_st, base_eligible=len(b_out), nogate_eligible=len(n_out),
                 base_rows=rows(b_out), added_rows=rows(add))
        if add:
            r["price_added"] = N.price(f"nogate added ({order})", Q, {e["mid"]: 2 for e in add}, covered, rng, "ICE/GL injected")
        if b_out:
            r["price_base"] = N.price(f"base arm b ({order})", Q, {e["mid"]: 2 for e in b_out}, covered, rng, "ICE/GL injected")
        res[order] = r
        print(order, json.dumps({k: v for k, v in r.items() if k not in ("base_rows", "added_rows")}, default=str)[:1500], flush=True)
        print(" added:", json.dumps(r["added_rows"], default=str), flush=True)
    json.dump(res, open(here / "work/c14_e_price.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
